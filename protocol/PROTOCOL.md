# Pre-registered analysis plan — Track A+ (Knee OA KL grading)

**Version 1.0 · frozen on:16 Nov 2026 \_\_\_\_ (date) · git commit: \_\_\_\_ (fill in after committing)**

This plan is committed **before** any Track A+ experiment is run. Any later change is logged in *Deviations* at the end, with date and reason; nothing above that line is edited after the freeze.

## 1\. Data

| Item | Value |
| :---- | :---- |
| Development \+ internal test | Kaggle `shashwatwork/knee-osteoarthritis-dataset-with-severity` (OAI-derived, Chen et al. 2019), DATA\_SIG `97a5689fef9becbb` |
| Folds | Existing patient-grouped `research_upgrade_v2/folds.csv` (5 folds, 6,604 images, 3,302 patients); sha256: `a8eee4bd04285a9aef3ebf2a61086a1b32989b8a58b682e802a2ecbdd4919de9` |
| Internal test | 1,656 images. **Already used once** (Notebooks 02 and FL final test). It is used **one more time**, in §6, and never for selection. |
| External test | Mendeley "Digital Knee X-ray Images", DOI 10.17632/t9ndx37v5h.1, two expert gradings. The knee-cropping rule (§5) is frozen before any model is scored on it. |
| Real sites | OAI clinical centre per participant, linked by participant ID from the official NDA OAI files. If unavailable, fallback F1 in §8. |

## 2\. Endpoints

* **Primary:** quadratic weighted kappa (QWK).  
* **Key secondary:** KL1 recall; macro-F1.  
* **Reported, never used for selection:** accuracy, balanced accuracy, grade MAE, within-±1, ECE, Brier.  
* All CIs: 95 % patient-level bootstrap (2,000 resamples; both knees of a patient move together).  
* Paired comparisons: patient-level paired bootstrap of the difference (B − A), two-sided bootstrap p.

## 3\. Hypotheses and decision rules

| ID | Hypothesis | Test | Supported if |
| :---- | :---- | :---- | :---- |
| H1 | Accuracy-tuned cut-points lower KL1 recall versus argmax decoding | Nested out-of-fold decoding (cuts fitted on 4 folds, applied to the 5th) for 5 architectures × seed 42 and 3 architectures × seeds 43–44 (11 models); paired bootstrap per model and on the pooled 3-seed ensemble | Pooled difference \< 0 with CI excluding 0, **and** the same sign in ≥ 9 of 11 models |
| H1b | QWK-tuned cut-points do not reduce KL1 recall versus argmax | Same design | Pooled CI for the difference includes or exceeds 0 |
| H2 | RA-FL-bal improves KL1 recall over FedAvg without losing QWK | 3 seeds per scenario; global validation split; paired per seed \+ pooled predictions | Mean KL1-recall gain \> 0 in the noisy-client scenario and in at least one other scenario, with pooled CI excluding 0, **and** pooled QWK difference \> −0.02 |
| H3 | The best federated model is non-inferior to the matched centralised Swin-T on QWK | Internal test (§6), paired bootstrap | Lower 95 % bound of (FL − central) QWK \> −0.02 |

Secondary hypotheses (H1b, H2's QWK clause, all per-scenario H2 tests) form one family: Holm-adjusted. A hypothesis that fails is reported as **not supported**, with its estimates. No hypothesis is added or reworded after results are seen.

## 4\. Models and selection rules (fixed now)

* **Centralised recipe:** unchanged (25 epochs, fixed cosine schedule, final weights, 5× head LR, class weights power 0.5, label smoothing 0.05). New runs set `cudnn.deterministic = True`.  
* **Seeds:** 42 (existing), 43, 44\. Architectures for new seeds: `swin_t`, `convnext_tiny`, `efficientnet_v2_s`.  
* **Ensemble:** chosen by out-of-fold **QWK** among subsets of the three architectures (seed-averaged).  
* **Decoders compared (H1):** argmax, accuracy-tuned cuts, QWK-tuned cuts, expected-grade rounding, prior-adjusted argmax (τ grid 0–1.5, step 0.1, tuned by QWK). Primary decoder for all later analyses: **argmax**.  
* **Federated:** Swin-T, 4 clients, 30 rounds, 1 local epoch, SGD lr 5e-3 momentum 0.9, batch 16, identical initialisation and partitions per seed. Round chosen by **global validation QWK**.  
* **Methods:** FedAvg; FedProx (μ \= 0.01); FedNova; RA-FL-loss (training loss, ablation); RA-FL-bal (grade-balanced NLL on each client's patient-grouped 15 % local validation split). RA-FL constants fixed: β \= 0.5, multiplier clipped to \[0.5, 2.0\]. **β is not tuned.**  
* **Scenarios:** (S1) Dirichlet α \= 0.5; (S2) real OAI sites (fallback F1); (S3) α \= 0.5 with the last client given 30 % adjacent-grade label noise (FedNova omitted in S3 to save compute).  
* **Leave-one-site-out (S2 only):** FedAvg and RA-FL-bal, seed 42, each site held out once.

## 5\. External dataset handling (frozen before scoring)

* Use version 1 exactly as downloaded; record the archive sha256.  
* Crop each radiograph to a square knee region using a fixed rule written and visually checked on 20 images **without** model outputs; resize to 224 px grayscale. Log every excluded image and why.  
* Score only the models listed in §6; no recalibration, no threshold changes.  
* Report against Expert I, Expert II, and the agreement subset (both experts identical).  
* Human reference: Expert I vs Expert II QWK and KL1 agreement (patient-level CIs where IDs allow; otherwise image-level, stated).

## 6\. The single second look at the internal test set (and the external set)

Run once, in one notebook execution, after all development choices above are complete:

1. Matched centralised Swin-T (Notebook 05 `central_reference`).  
2. The QWK-selected 3-seed centralised ensemble (argmax).  
3. FedAvg and RA-FL-bal, scenario S2 (or S1 under fallback F1), all 3 seeds, each at its validation-QWK-selected round; reported per seed and as mean ± SD.

The first-look test results (centralised ensemble 71.3 %, FL Swin-T models) are reported unchanged.

## 7\. Uncertainty (block 1G)

Ordinal APS (contiguous sets), α \= 0.10, marginal and per-grade (Mondrian). Calibration uses the out-of-fold predictions of the same model type that is evaluated; calibration/evaluation splits are patient-grouped. Reported on the internal test and external sets: coverage, mean set size, singleton rate, per grade.

## 8\. Human reference (no new raters; clinician study out of scope for the MSc by supervisor decision)

* **External experts:** Expert I vs Expert II on the external dataset: QWK, exact agreement, KL1 agreement, confusion matrix; image-level bootstrap CIs (no patient IDs are published).  
* **OAI repeat readings:** for every Kaggle development and test knee that has an official OAI KL reading for the same visit, agreement between that reading and the Kaggle label: QWK, exact agreement, KL1 agreement, by grade; patient-level CIs. Only labels are compared; no model output is involved, so this does not count as a test-set use.  
* **Model on the human scale:** model-vs-label agreement is reported next to reader-vs-reader agreement on both datasets, with the same metrics and CIs. This is descriptive; no model is changed in response.  
* **Explanations (optional):** model-randomisation sanity check and joint-region heat-map mass for 250 development images (50 per grade, seed 2026); reported as technical validity only.

**Fallbacks (pre-specified):** F1 no site variable → S2 is replaced by Dirichlet α \= 0.1; leave-one-site-out is dropped; the external dataset is **never** used as a training client, so it stays an independent test set. F2 no OAI repeat readings → the human reference uses the external experts only. F3 compute shortfall → drop, in order: Mondrian sets, the third FL seed in S3.

## 9\. Deviations

| Date | Section | Change | Reason |
| :---- | :---- | :---- | :---- |
| 16 Nov 2026 | §1, §3 (H2), §8 | No OAI access, so no real-site map: S2 used pre-registered fallback F1 (Dirichlet α \= 0.1); leave-one-site-out skipped | OAI data access not obtainable within the project timeline |
| 16 Nov 2026 | §8 | No clinician / new-rater study; human reference limited to the two Mendeley experts | Supervisor decision |
| 16 Nov 2026 | §5 | External images paired by pixel SHA-256 rather than file name | File names encode the grade, so name-based pairing was invalid; fixed before any model was scored |
| 16 Nov 2026 | §5 | Over-exposed images (\>50% saturated pixels) excluded; crop side\_frac set to 1.0 | Found while viewing 60 external images to set the crop rule; rule frozen 2026-11-16T20:54:18, before any model was scored |
| 20 Nov 2026 | §4 | QWK-tuned cut-points added as a secondary decoder in 1F (argmax remains primary) | 1C nested development results: \+0.019 QWK, \+8.4 pts KL1 recall vs argmax |
| 21 Nov 2026 | §6 | Post-hoc descriptive confusion-matrix analysis of the final ensemble (internal and external); no model, threshold or result changed | Added after 1F to explain the external accuracy drop; reported as exploratory |
| 21 Nov 2026 | §5, §6 | Exploratory analysis 1H: few-shot recalibration and label-free normalisation on the external set; no primary result, model or hypothesis changed; internal test set not used | Added after 1F to test whether the external drop is a fixable grade-boundary shift |

&nbsp;