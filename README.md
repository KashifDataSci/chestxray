# AI-Assisted Chest X-ray Report Drafting: Technical README (A to Z)
Multimodal system on the IU X-Ray collection: it **detects findings** on frontal and lateral chest X-rays, **retrieves** similar real cases, and **drafts the Findings section** of the report for a clinician to review. Platform: Google Colab (T4 GPU). Research prototype, **not a medical device**.

This README explains how every part works technically: data, features, models, training, decoding, metrics, protocols, files, current results and what is still pending.

---

## Contents
1. [The three problem statements](#1-the-three-problem-statements)
2. [System overview and data flow](#2-system-overview-and-data-flow)
3. [Dataset and preprocessing](#3-dataset-and-preprocessing)
4. [Image features: two frozen encoders](#4-image-features-two-frozen-encoders)
5. [Module A: findings classifier](#5-module-a-findings-classifier)
6. [Retrieval and the finding-driven sentence bank](#6-retrieval-and-the-finding-driven-sentence-bank)
7. [Module B: report generator](#7-module-b-report-generator)
8. [Decoding and draft selection](#8-decoding-and-draft-selection)
9. [Hybrid CNN bake-off](#9-hybrid-cnn-bake-off)
10. [Evaluation metrics and protocols](#10-evaluation-metrics-and-protocols)
11. [Results obtained so far](#11-results-obtained-so-far)
12. [Existing work and where we stand](#12-existing-work-and-where-we-stand)
13. [Product layer and safety](#13-product-layer-and-safety)
14. [Notebook and file map, how to run](#14-notebook-and-file-map-how-to-run)
15. [Project history and decisions](#15-project-history-and-decisions)
16. [Deployment: which files are the final model](#16-deployment-which-files-are-the-final-model)
17. [Status: what was run and what was not](#17-status-what-was-run-and-what-was-not)
18. [Limitations](#18-limitations)
19. [Glossary](#19-glossary)
20. [References with dates](#20-references-with-dates)

---

## 1. The three problem statements
**PS1: Detect.** Recognise 21 chest findings (14 CheXpert labels plus 7 frequent IU-specific ones) from the frontal and lateral X-ray of a study, although the data is small (3,666 studies) and many findings are rare (in the test split pneumonia has 0 positives, consolidation 4, pleural-other 3).

**PS2: Describe.** Generate Findings text that **states the detected findings**. Because most reports are normal, plain image-to-text models drift to a generic normal report (hallucination of normality, missed abnormalities).

**PS3: Trust.** Evaluate honestly and deliver safely: a leakage-free patient-level split, targets that do not contain anonymisation tokens or references to prior studies, clinically oriented metrics beyond word overlap, confidence intervals, and a clinician-in-the-loop interface.

How the modules map: Module A solves PS1, Module B solves PS2, the evaluation protocol and product layer solve PS3.

## 2. System overview and data flow
```
raw data: indiana_projections.csv (images) + indiana_reports.csv (reports)
   │  join on uid, patient id from file name, patient-level split
   ▼
study_table.csv  (labels, cleaned targets, frontal/lateral file lists, split)
   │
   ▼  decode each image once at 448x448 grayscale
RAD-DINO (ViT-B/14, frozen)           -> 65 tokens x 768
CNN (DenseNet-121 or bake-off winner) -> 17 tokens x C       (cached in Drive)
   │
   ▼  Module A: gated cross-view classifier (5-fold by patient, 2 seeds)
21 finding probabilities (out-of-fold for training studies) + validation thresholds -> "detected findings"
   │
   ├─► study retrieval: 3 similar training studies (image similarity + findings agreement)
   ├─► sentence bank: for each detected finding, the best real sentence stating it
   ▼
Module B: Flan-T5 reads [text prompt ; visual tokens] and writes the draft Findings
   │  several beam candidates -> consensus + findings-consistency selection
   ▼
product: editable draft, finding probabilities, attention map, similar reports, warnings, sign-off before export
```
Key design principle: **every probability or tag used for training a downstream module is out-of-fold**, so the training distribution of "detected findings" matches what the model sees at test time.

## 3. Dataset and preprocessing
**Source.** Indiana University chest X-ray collection (OpenI). Two CSVs: `indiana_projections.csv` (one row per image: `uid`, `filename`, `projection` Frontal/Lateral) and `indiana_reports.csv` (one row per study: `uid`, `MeSH`, `Problems`, `indication`, `comparison`, `findings`, `impression`). They join on `uid`.

**Audit.** 7,466 images, 3,851 reports; no missing or unreadable files. After requiring a frontal image: **3,666 studies, 2,326 patients, 3,376 studies with both views**.

**Patient identity.** The CSVs contain no patient column; the patient code is the `IM-xxxx` part of the file name (an assumption to confirm with the supervisor).

**Split.** By patient: train 2,916 / validation 385 / test 365 studies (357 with labels). An assertion checks that no patient appears in two splits. For the generator, studies whose cleaned Findings text has at least three words are kept: 2,526 / 332 / 336.

**Labels (21).** Derived from the `Problems` and `MeSH` columns:
* if the only term is "normal" then *No Finding* = 1;
* each CheXpert label has a list of Problems terms (for example *Lung Opacity* includes opacity, infiltrate, consolidation, atelectasis, edema terms; *Support Devices* includes catheters, stents, pacemaker terms);
* *Enlarged Cardiomediastinum* and *Pleural Other* use regular expressions over MeSH;
* seven extra labels cover frequent IU findings that CheXpert lacks: calcified granuloma, degenerative spine, scoliosis, emphysema/COPD, scarring, aortic abnormality, hiatal hernia;
* studies annotated only "No Indexing" (86) are **unlabelled** and excluded from classifier training and scoring (otherwise they would look like all-negative examples).

**Report cleaning (generator targets).** Findings section only. Steps per sentence: drop sentences that refer to a prior study (words like comparison, prior, unchanged, interval, stable); replace `XXXX` ("no XXXX of" becomes "no evidence of", other occurrences removed); lower-case; remove digits and non-letters; drop sentences under 3 words; join with " . "; truncate to 60 words (R2Gen convention). A second version keeps `XXXX` and comparison sentences (R2Gen-style "raw" reference) for comparison with the literature.

**Image preprocessing.** `load_gray`: open, convert to grayscale, resize to 448x448 (bilinear, no cropping), uint8. The same function is used for training data and the demo.

## 4. Image features: two frozen encoders
Frozen encoders are a deliberate choice: ~2,900 training studies are too few to fine-tune large networks without over-fitting, and cached features make training take minutes.

**RAD-DINO** (`microsoft/rad-dino`, ViT-B/14, self-supervised on a large chest X-ray collection). Input: 448x448, replicated to 3 channels, normalised with the model's mean/std, fp16. 14-pixel patches give a 32x32 grid = 1,024 patch tokens. The grid is average-pooled to 8x8 (64 tokens) and the CLS token is kept: **65 tokens x 768**.

**CNN branch** (default: TorchXRayVision DenseNet-121, CheXpert weights). Input resized to 224, TorchXRayVision normalisation `(x*2-1)*1024`. Final feature map 1024x7x7 after ReLU. Tokens: 1 global mean + 4x4 adaptive average pool (16) = **17 tokens x 1024**. The CheXpert weights are used instead of the "all datasets" weights because the latter include the OpenI images (test leakage).

Features are stored per image as fp16 arrays (`feats_v2.npz`, plus `cnn_<name>.npz` for other CNNs).

## 5. Module A: findings classifier
Input per study: frontal tokens and (if present) lateral tokens from both encoders. Output: 21 probabilities.

**Token embedding.** `LayerNorm + Linear` maps RAD tokens (768) and CNN tokens (C) to d = 256. A learned positional embedding per token index and a learned view embedding (frontal / lateral) are added. During training a random 15% of token positions is dropped (same positions for both views in a batch).

**Per-view encoders.** One pre-norm Transformer encoder layer per view (4 heads, feed-forward 512, GELU, dropout 0.15).

**Gated cross-view fusion.** With frontal tokens F and lateral tokens L:
```
A = MultiHeadAttention(query = LN(F), key = LN(L), value = LN(L))      # frontal asks, lateral answers
g = sigmoid( MLP([F ; A]) ) * has_lateral                              # one scalar gate per frontal token
F' = F + g * A
```
The gate bias is initialised to -1 (g starts near 0.27), and `has_lateral = 0` forces g = 0, so a missing lateral view falls back to the frontal stream. The residual form means that if the lateral view carries no extra signal, the model can learn g close to 0 and is no worse than frontal-only.

**Label-query decoder.** A final Transformer layer processes F'. Then 21 learned query vectors attend to the tokens by multi-head attention; each attended vector `o_k` gives the logit `z_k = w_k . o_k + b_k` (a separate weight vector per finding). The attention weights double as an attention map.

**Loss: Asymmetric Loss** (gamma_neg = 4, gamma_pos = 1, probability margin 0.05). For probability p and label y:
```
L = - [ y (1-p)^gamma_pos log p  +  (1-y) p_m^gamma_neg log(1-p_m) ],   p_m = max(p - 0.05, 0)
```
It down-weights easy negatives, which dominate rare-finding labels.

**Optimisation.** AdamW (lr 3e-4, weight decay 0.05), batch 64, cosine schedule with 5% warm-up, gradient clipping 5, up to 40 epochs, early stopping (patience 8) on validation mAP over labels with at least 3 positives. During training one frontal and one lateral image per study is sampled at random from the available ones.

**Cross-fitting by patient.** The known training studies are split into 5 folds by patient. Each fold model trains on 4 folds and predicts the held-out fold (out-of-fold, OOF); validation, test and unlabelled studies are predicted by all models and averaged. Two seeds give 10 models. The final probability matrix therefore contains OOF probabilities for training studies and ensemble probabilities for the rest. Thresholds are tuned **on validation only**: for each label with at least 8 validation positives, the threshold in 0.05 to 0.95 (step 0.01) that maximises F1; other labels use the median of the tuned thresholds.

## 6. Retrieval and the finding-driven sentence bank
**Study embedding** (frozen features only, so it is identical for all studies): for a view, concatenate L2-normalised [RAD-DINO CLS, RAD-DINO mean patch, CNN global token] divided by sqrt(3); the study embedding is the normalised sum of the frontal embedding and 0.5 x the lateral embedding.

**Pathology-aware retrieval.** For a query q and training study j:
```
score(q, j) = cos(E_q, E_j) + 0.5 * cos( P_q , Y_j )
```
where `P_q` are the query's predicted probabilities (OOF for training queries) and `Y_j` are the candidate's true findings (predicted ones if unlabelled). Top-3 are retrieved. **Leakage control:** under the strict protocol, candidates of the same patient are banned; the database is the training split only.

**Sentence bank.** Every sentence of every training report is tagged with the findings it states by a rule-based, negation-aware extractor (regular expressions per finding; a negation cue such as "no", "without", "free of" before the match cancels it). For each finding the bank stores unique sentences and the training studies they came from.

**Evidence sentences.** For a query, take up to 3 detected findings (probability above the validation threshold, ordered by probability). For each, among the bank sentences that state the finding, choose the one whose source study is **most similar to the query** (maximum similarity over its source studies, same-patient sources banned). Up to 4 evidence sentences go into the prompt. This gives the decoder real wording for exactly the findings the classifier detected, including rare ones.

## 7. Module B: report generator
**Backbone.** Flan-T5-Base (encoder-decoder, ~250M parameters; `flan-t5-large` is a configuration switch, with Adafactor and gradient checkpointing enabled automatically).

**Text prompt.** `detected: <findings> . evidence: <s1> | <s2> . case 1: <report> case 2: ... case 3: ... [indication: <text> .] write the findings.` (retrieved reports truncated to 40 words, evidence to 30 words, prompt to 512 tokens).

**Visual prefix.** Frozen tokens become decoder inputs:
1. RAD tokens of each view: `LN + Linear + GELU + Linear` to the T5 width (768), plus positional and view embeddings.
2. **Gated cross-view fusion** (8 heads) fuses frontal RAD tokens with lateral ones (same equations as Module A).
3. CNN tokens of each view are projected the same way and appended (lateral tokens zeroed when absent). Total **65 + 17 + 17 = 99 visual tokens**.
4. Optional **prototype memory**: 64 learned vectors; every visual token cross-attends to them; the result is added through a learned gate (initialised at sigmoid(-1)), a cross-modal prototype idea from the literature.
5. A parameter-free LayerNorm and a learnable scale, initialised to the standard deviation of T5's embedding table, put the tokens on the same scale as word embeddings.

The T5 encoder reads `[prompt embeddings ; visual tokens]` as `inputs_embeds` with an attention mask; 10% of the visual tokens are randomly masked during training.

**Loss.** Token-level cross-entropy on the cleaned Findings (padding ignored). Optional **image-text matching loss** (weight 0.1): mean visual token -> Linear(256) and the mean T5 embedding of the target tokens -> Linear(256), both L2-normalised, scaled by a learned temperature, symmetric cross-entropy over the batch; pairs of studies with **identical finding vectors are excluded from the negatives** (they are not true negatives).

**Abnormal-aware training.** Abnormal studies are sampled twice as often per epoch (mitigates the normal-report bias).

**Optimisation.** AdamW (lr 2e-4 for T5, 1e-3 for new modules, weight decay 0.01), batch 8, up to 14 epochs, early stopping (patience 3) on validation loss, fp32 (Flan-T5 is unstable in fp16 on a T4).

## 8. Decoding and draft selection
1. **Beam search** with several returned candidates (settings tried: 4 beams x 1 candidate; 6 x 6 with length penalty 1.0; 8 x 8 with length penalty 1.5), no repeated 4-grams, at most 110 new tokens, then truncated to 60 words.
2. **Selection of one draft:**
   * *Consensus (minimum Bayes risk):* score each candidate by its mean agreement with the others, agreement = 0.5 x (ROUGE-L + unigram F1);
   * *Findings consistency:* add `lam` x F1 between the findings mentioned in the candidate (extractor above) and the findings detected in the image.
3. The beam setting and `lam` in {0, 1, 2} are chosen on the **validation** split (BLEU-1 + ROUGE-L), then applied once to test.
4. An **ensemble** pools candidates from several variants and applies the same selection.

## 9. Hybrid CNN bake-off
The CNN partner of RAD-DINO is chosen by measurement, not assumption. Candidates (all frozen, 17 tokens each): TorchXRayVision DenseNet-121 trained on CheXpert, MIMIC-CXR (CheXpert labels) and PadChest; ConvNeXt-Base (ImageNet-22k), EfficientNetV2-M (ImageNet-21k), ResNet-50 (ImageNet-1k). Each CNN is trained **alone** and **as a hybrid with RAD-DINO** with the same classifier, folds, loss and thresholds (3 folds, 1 seed for ranking). The hybrid with the best **validation mAP** wins and is retrained with 5 folds x 2 seeds. Output files can replace the classifier probabilities and CNN tokens in the generator.

## 10. Evaluation metrics and protocols
**Classifier.** AUROC and average precision per finding; F1 per finding at validation thresholds; macro-F1 over CheXpert labels present in the test split ("present"); macro-F1 restricted to labels with at least 10 test positives; micro-F1; 95% bootstrap interval (300 resamples).

**Generator (pycocoevalcap-equivalent implementations).**
* BLEU-n: clipped n-gram precision, geometric mean with brevity penalty, computed at corpus level.
* ROUGE-L: longest-common-subsequence F-measure with beta = 1.2.
* **Clinical F1:** the negation-aware extractor is applied to generated and reference texts; micro-F1 over all 14 CheXpert decisions and macro-F1 over labels with at least one reference positive. This is an approximation of CheXbert-style evaluation, not CheXbert itself.
* Additional diagnostics: share of distinct drafts, normal-versus-abnormal breakdown, finding-level recall (does the draft state what the reference states).
* In the improved generator notebook also: METEOR, ROUGE-1/2, sample-averaged BLEU-1.

**Baselines.** Constant normal template; copy of the top-1 retrieved report; a non-neural composition of the nearest report's normal sentences plus the evidence sentences.

**Protocols.** `strict` = patient-level split, cleaned targets, selection on validation only (main result). `mirror` = random study-level 80/10/10 split with raw text, to compare with papers that most likely used a looser protocol; it is optimistic by design and must be labelled as such.

## 11. Results obtained so far
Classifier (test, 357 labelled studies, RAD-DINO + CheXpert DenseNet, gated cross-view):

| Metric | Value |
|---|---|
| Mean AUROC, 14 CheXpert labels | 0.889 |
| Mean AUROC, all 21 findings | 0.883 |
| Macro-F1 (14, present in test) | 0.394 (95% CI 0.338 to 0.448) |
| Macro-F1 (labels with 10+ positives) | 0.482 |
| Micro-F1 (14) | 0.555 |

Ablation (same data, folds, loss): RAD-DINO alone 0.888 AUROC; DenseNet alone 0.776; gated 0.889 / macro-F1 0.394; concatenation 0.883 / 0.376; frontal-only 0.890 / 0.411 (differences inside the confidence interval, so no measurable lateral-view gain on IU).

Strongest findings (test AUROC, labels with 10+ positives): pleural effusion 0.943, enlarged cardiomediastinum 0.938, cardiomegaly 0.932, emphysema 0.911, aortic abnormality 0.892.

Generator (strict protocol, 336 test studies):

| System | BLEU-1 | BLEU-4 | ROUGE-L | Clinical micro-F1 | Clinical macro-F1 | Distinct drafts |
|---|---|---|---|---|---|---|
| Constant template | 0.369 | 0.090 | 0.293 | 0.561 | 0.060 | 0.3% |
| Copy top-1 retrieved report | 0.336 | 0.089 | 0.261 | 0.456 | 0.197 | 56.0% |
| Generator + retrieval | 0.388 | 0.113 | 0.306 | 0.566 | 0.093 | 9.8% |
| Generator, visual + findings | 0.435 | 0.143 | 0.322 | 0.566 | 0.062 | 6.5% |
| Consensus ensemble | 0.429 | 0.139 | 0.325 | 0.570 | 0.062 | 6.5% |

(Source: `stage2v2_results.csv` and `stage2v2_main_metrics.json`.) Note that the copy-the-nearest-report baseline has the highest clinical macro-F1: real retrieved reports keep abnormal content that the generator smooths into normal wording. Normal studies: BLEU-1 0.468, ROUGE-L 0.351; abnormal studies: 0.403 and 0.313.

**Main finding of the analysis.** The two most common drafts make up 56.8% of the test set, and the drafts reproduced none of the reference's lung-opacity (0 of 43), lung-lesion (0 of 27), atelectasis (0 of 22), cardiomegaly (0 of 13) or effusion (0 of 11) mentions, although the classifier detects several of them well. This is the motivation for the evidence-sentence generator.

## 12. Existing work and where we stand
Published numbers use different splits and references, so they are **not directly comparable** with ours (section 18 gives the sources):

| Work | Setting | BLEU-1 | BLEU-4 | ROUGE-L |
|---|---|---|---|---|
| R2Gen (EMNLP 2020) | standard IU split | 0.470 | 0.165 | 0.371 |
| R2GenCMN (ACL 2021) | standard IU split | 0.475 | 0.170 | 0.375 |
| FAST-MRG (Sci. Reports, 2026) | random split, single image | 0.373 | 0.227 | 0.332 |
| ClinCrossT5 (Intell.-Based Med., 2026) | random 80:10:10 | 0.544 | 0.360 | 0.494 |
| ChestX-Transcribe (Front. Digit. Health, 2025) | split not described | 0.675 | 0.472 | 0.698 |
| Rana et al. Model 4 (Procedia CS, 2025) | random 80/20 | 0.74 | 0.29 | 0.45 |
| **Ours (strict, patient-level)** | patient-level, cleaned targets | 0.429 | 0.139 | 0.325 |

Honest reading: under our strict protocol the generator is above its own baselines but **below the published generation systems**, and we do not claim to beat them. The papers' high scores likely reflect looser protocols (random or undescribed splits, raw text); this is a hypothesis, to be tested by the `mirror` protocol. Where we add value is detection (a 21-finding classifier, which most generation papers lack), out-of-fold tagging, leakage-free evaluation, clinical-style metrics and the safety-oriented interface.

## 13. Product layer and safety
Gradio app (Colab, public link): frontal upload, optional lateral view and indication; editable draft; finding probabilities; attention map (attention of the top finding's query over the 8x8 RAD-DINO grid); three similar historical reports; warnings (low similarity to any historical case, missing lateral view, draft-versus-classifier disagreement); a sign-off checkbox and reviewer name that **lock the export** until completed. All text is labelled "draft for clinician review"; retrieved reports are marked as other patients' text. The app currently uses the earlier prompt format and needs updating for the improved generator.

## 14. Notebook and file map, how to run
| Step | Notebook | Purpose | Time (estimate) |
|---|---|---|---|
| 1 | `v2_NB1_Encoders_GatedFusion_Classifier` | features, classifier, ablation | 40 to 60 min first run |
| 2 | `v2_NB2_RAG_Report_Generator` | first generator, baselines, tables | 1 to 1.5 h |
| 3 | `FYP_v4_Hybrid_ViT_CNN_Encoder` | CNN bake-off, hybrid classifier | about 1 h |
| 4 | `FYP_v3_Improved_Report_Generator` | evidence sentences, prototype memory, matching loss, abnormal-aware training, consistency selection, two protocols | 1 to 1.5 h per variant |
| 5 | `v2_NB3_Product_Demo` | Gradio app | 5 min |

All outputs go to `MyDrive/iu_xray_v2/`; notebooks cache features and finished runs and resume after a disconnect.

*`v3_results_strict_hybrid.csv` (generator results), `v3_v3_full_strict_hybrid.pkl/.pt` and `v3_v3_evidence_strict_hybrid.pkl/.pt` (the two generator variants: candidates and weights; the doubled `v3_` is only because the variant names start with `v3_`), `v4_bakeoff.pt` and `v4_final.pt` (resume checkpoints of the hybrid-encoder notebook). The suffix `_strict_hybrid` means: strict patient-level protocol, hybrid encoder inputs (`PROBS_FILE` / `CNN_FILE` set). Not visible in the screenshot but written by the same notebooks: `v3_main_metrics_strict_hybrid.json`, `v3_generated_test_reports_strict_hybrid.csv`, `v3_bundle_strict_hybrid.pt`, `v3_bank_strict_hybrid.pkl`, `stage1v4_probs.npz`, `stage1v4_models.pt`, `stage1v4_results.json`, `stage1v4_bakeoff.csv`, `stage1v4_comparison.csv`, `cnn_<name>.npz`. Important files: `study_table.csv`, `feats_v2.npz`, `v2_common.py`, `stage1v2_*` (classifier results), `stage2v2_*` (generator results), `cnn_<name>.npz`, `stage1v4_*`, `v3_*`. Use a T4 GPU runtime and keep Internet on for model downloads.

## 15. Project history and decisions
1. **First version (retrieval).** Embed X-rays, retrieve the nearest report. Rejected as the main idea because it copies text and does not generate; kept as a baseline and as an evidence panel.
2. **Trained generator.** Image tokens + Transformer decoder trained on X-ray/report pairs, then a Flan-T5 generator with disease tags (cleaned targets, patient-level split). Tags did not help at first because training tags were cleaner than test tags.
3. **Classifier and generator, "v2".** RAD-DINO + CheXpert DenseNet features, gated cross-view classifier with 5-fold cross-fitting (out-of-fold tags), retrieval-augmented Flan-T5 with consensus decoding. Results in section 11.
4. **Literature analysis.** Four papers were analysed in detail (ChestX-Transcribe 2025, Rana et al. 2025, FAST-MRG 2026, ClinCrossT5 2026). Their reported scores are higher than ours but use random or undescribed splits and raw targets; the decision was **not to claim to beat them**, to evaluate under a matched `mirror` protocol, and to reproduce FAST-MRG and ClinCrossT5 under our split (planned, section 17).
5. **Honest diagnosis.** The generator mostly writes normal wording (section 11). This led to the improved generator "v3": evidence sentences, prototype memory, image-text matching loss, abnormal-aware training and consistency selection.
6. **Hybrid encoder, "v4".** Instead of assuming a CNN, a bake-off of six CNNs (alone and as a hybrid with RAD-DINO) chooses the partner on validation only.
7. **Run on Colab.** The v3 generator (variants `v3_full`, `v3_evidence`) and the v4 hybrid notebook have been run in the strict protocol with the hybrid encoder (Drive files dated 23 Dec). Their numbers have not been shared in this conversation, so they are not quoted here (section 17 explains how to read them).

## 16. Deployment: which files are the final model
**Which generator `.pt` is final.** There are two candidates, `v3_v3_full_strict_hybrid.pt` and `v3_v3_evidence_strict_hybrid.pt`. The notebook picked the best one **on the validation split** and wrote its name into the bundle. Read it with:
```python
import torch
OUT = "/content/drive/MyDrive/iu_xray_v2"
b = torch.load(f"{OUT}/v3_bundle_strict_hybrid.pt", map_location="cpu", weights_only=False)
print("FINAL GENERATOR FILE:", b["state_file"], "| variant:", b["variant"], "| decoding:", b["dec_cfg"])
```
Choose by validation, never by the test numbers in the results CSV.

**Complete deployable set** (all in `MyDrive/iu_xray_v2/`):
| File | Role |
|---|---|
| the generator file printed above (about 580 MB, fp16 weights) | Flan-T5 + visual prefix (+ prototype memory, matching head) |
| `v3_bundle_strict_hybrid.pt` | variant flags, decoding setting (beams, length penalty, candidates, MBR, `lam`), prompt limits, `probs_file`, `cnn_file`, `cnn_dim` |
| `v3_bank_strict_hybrid.pkl` | sentence bank, training embeddings, training findings, training reports (retrieval database) |
| `stage1v4_models.pt` | classifier ensemble (10 states), configuration, validation thresholds |
| `v2_common.py` | shared code: encoders, classifier, gated fusion, retrieval, metrics |
| `stage1v4_results.json` | records which CNN won the bake-off (`best_cnn`, `cnn_file`, `cnn_dim`) |

**Not for deployment:** `v4_final.pt` and `v4_bakeoff.pt` (resume checkpoints), `*.pkl` candidate files of the generator variants (cached decoding results), and the losing variant's `.pt`.

**Inference algorithm for one new patient** (what a deployed app must do, in order):
1. Load the images with `load_gray` (448x448 grayscale).
2. Extract RAD-DINO tokens (65 x 768) and the winning CNN's tokens (17 x C); a missing lateral view means zero tokens and `has_lateral = 0`.
3. Run all 10 classifier states, average the probabilities, apply the saved thresholds: detected findings and the attention map.
4. Compute the study embedding and retrieve 3 similar training studies (image similarity + 0.5 x findings agreement) from the bank; select evidence sentences for the detected findings.
5. Build the text prompt (`detected` / `evidence` / `case 1..3` / optional `indication` / `write the findings.`).
6. Run the generator with the bundle's beam settings, select one candidate with the bundle's `mbr` and `lam`, trim to 60 words.
7. Show the draft, probabilities, similar reports and warnings; lock export until sign-off.

**What still has to be done before deploying.**
* The classes `PrototypeMemory`, `VisualPrefixV3` and `ReportModelV3` and the prompt/evidence functions currently exist **only inside the v3 generator notebook**, not in `v2_common.py`, and the existing demo notebook uses the older prompt and bundle format. A new demo notebook (or a shared module containing these classes) is required; the saved weights alone cannot be loaded without them.
* At run time the app also downloads RAD-DINO, Flan-T5 and the winning CNN's weights from their libraries (Internet required on first use).
* Use the same package versions as in training (PyTorch, transformers, timm, torchxrayvision) to avoid state-dict mismatches.
* Google Drive is 93% full (14.1 of 15 GB): copy the deployable set elsewhere first; only then delete `v4_bakeoff.pt` and the losing variant's `.pt` if space is needed.

## 17. Status: what was run and what was not
* **Run on Colab, results shared and reported in section 11:** the classifier notebook and the first generator notebook (`stage1v2_*`, `stage2v2_*`).
* **Run on Colab, results not yet shared with me:** the hybrid-encoder notebook (`v4_*`, `stage1v4_*`) and the improved generator notebook (`v3_*_strict_hybrid`), as shown by the Drive files. To read their numbers run:
```python
import pandas as pd, json
OUT = "/content/drive/MyDrive/iu_xray_v2"
print(pd.read_csv(f"{OUT}/stage1v4_bakeoff.csv").to_string(index=False))        # CNN bake-off, sorted by validation mAP
print(pd.read_csv(f"{OUT}/stage1v4_comparison.csv").to_string(index=False))     # final hybrid vs the earlier classifier
print(json.load(open(f"{OUT}/stage1v4_results.json")))                          # chosen CNN and headline metrics
print(pd.read_csv(f"{OUT}/v3_results_strict_hybrid.csv", index_col=0).round(3).to_string())   # generator table
```
Paste the printed tables to update sections 11 and 12 with the real v3/v4 numbers.
* **Not executed in my development environment:** none of the neural code could be run there (no PyTorch, no model downloads); my checks were syntax checks of every cell and tests of the numpy-only functions (sentence bank, evidence retrieval, selection, ROUGE/BLEU, baselines) on the real study table.
* **Planned, not started:** reproduction of FAST-MRG and ClinCrossT5 under our split; the matched-protocol (`mirror`) run of the improved generator; an updated demo for the final model; the presentation (started, not finished). Unspecified paper details (decoder checkpoint, decoding method, Clinical-T5 weight access, the 14-label keyword rules, CheXbert weights) must be fixed as documented assumptions first.
* **No guaranteed outcome:** BLEU-1 above 0.48 and ROUGE-L above 0.38 are targets, not results.

## 18. Limitations
Small, single-centre, mostly-normal dataset; labels come from indexing terms, not radiologist reading of the images; patient identity inferred from file names; rule-based finding extractor (approximation of CheXbert); frozen encoders; generator drafts mostly normal wording so far; no radiologist evaluation; no external validation (for example MIMIC-CXR); the demo is not yet updated to the newest generator.

## 19. Glossary
* **AUROC / AP:** ranking quality of probabilities / average precision. **F1:** harmonic mean of precision and recall (macro = average over findings, micro = pooled).
* **BLEU / ROUGE-L / METEOR:** word-overlap metrics between draft and reference.
* **Token:** a vector for one image region or word piece. **Cross-attention:** one token set reads from another. **Gate:** learned number in (0,1) scaling how much information passes.
* **Out-of-fold (OOF):** a prediction made by a model that never trained on that patient.
* **MBR:** minimum Bayes risk, choose the candidate most similar to the others. **RAG:** retrieval-augmented generation.
* **Frozen:** weights not updated. **Flan-T5:** instruction-tuned text-to-text Transformer.

## 20. References with dates
Dates are given as year of publication; please verify titles and venues in the originals before citing.
* Demner-Fushman et al. (2016). *Preparing a collection of radiology examinations for distribution and retrieval.* JAMIA. (IU X-Ray)
* Rajpurkar et al. (2017). *CheXNet: Radiologist-level pneumonia detection on chest X-rays with deep learning.* arXiv.
* Jing, Xie, Xing (2018). *On the automatic generation of medical imaging reports.* ACL.
* Li et al. (2018). *Hybrid retrieval-generation reinforced agent for medical image report generation.* NeurIPS.
* Wang et al. (2018). *TieNet: Text-image embedding network for common thorax disease classification and reporting in chest X-rays.* CVPR.
* Irvin et al. (2019). *CheXpert: A large chest radiograph dataset with uncertainty labels and expert comparison.* AAAI.
* Liu et al. (2019). *Clinically accurate chest X-ray report generation.* MLHC.
* Chen et al. (2020). *Generating radiology reports via memory-driven Transformer (R2Gen).* EMNLP.
* Smit et al. (2020). *CheXbert: Combining automatic labelers and expert annotations for accurate radiology report labeling using BERT.* EMNLP.
* Lewis et al. (2020). *Retrieval-augmented generation for knowledge-intensive NLP tasks.* NeurIPS.
* Chen et al. (2021). *Cross-modal memory networks for radiology report generation (R2GenCMN).* ACL.
* Ridnik et al. (2021). *Asymmetric loss for multi-label classification.* ICCV.
* Wang et al. (2021). *A self-boosting framework for automated radiographic report generation.* CVPR.
* Zhou et al. (2021). *Visual-textual attentive semantic consistency for medical report generation.* ICCV.
* Jain et al. (2021). *RadGraph: Extracting clinical entities and relations from radiology reports.* NeurIPS Datasets and Benchmarks.
* Cohen et al. (2022). *TorchXRayVision: A library of chest X-ray datasets and models.* MIDL.
* Wang, Bhalerao, He (2022). *Cross-modal prototype driven network for radiology report generation (XPRONET).* ECCV.
* Chung et al. (2022). *Scaling instruction-finetuned language models (Flan-T5).* arXiv (JMLR 2024).
* Huang, Zhang, Zhang (2023). *KiUT: Knowledge-injected U-Transformer for radiology report generation.* CVPR.
* Wang et al. (2023). *R2GenGPT: Radiology report generation with frozen LLMs.* Meta-Radiology.
* Pérez-García et al. (2024). *RAD-DINO: Exploring scalable medical image encoders beyond text supervision.* arXiv (Nature Machine Intelligence 2025).
* Bannur et al. (2024). *MAIRA-2: Grounded radiology report generation.* arXiv.
* Aksoy et al. (2024). *Beyond images: an integrative multi-modal approach to chest X-ray report generation.* Frontiers.
* Rana, Thakkar, Shah (2025). *An experimentation for generating text-based medical report from chest X-ray images using attention based deep learning models.* Procedia Computer Science 258.
* Singh and Singh (2025). *ChestX-Transcribe: a multimodal transformer for automated radiology report generation from chest X-rays.* Frontiers in Digital Health 7. (published 21 January 2025)
* Ucan, Kaya, Kaya, Alhajj (2026). *A lightweight transformer-based hybrid encoder-decoder model for chest X-ray medical report generation (FAST-MRG).* Scientific Reports 16:8645 (published 11 March 2026).
* Khairnar and Sane (2026). *A retrieval-augmented, disease-aware multimodal framework for clinically grounded chest X-ray report generation (ClinCrossT5).* Intelligence-Based Medicine 16:100519 (online 7 November 2026).
* ReXrank benchmark (2026), as cited in our literature analysis document.
* Kumar and Byrne (2004). *Minimum Bayes-risk decoding for statistical machine translation.* HLT-NAACL. Papineni et al. (2002) BLEU, ACL. Lin (2004) ROUGE. Banerjee and Lavie (2005) METEOR.
