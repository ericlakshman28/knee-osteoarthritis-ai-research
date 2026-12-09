[README (6).md](https://github.com/user-attachments/files/36124577/README.6.md)
# Explainable Deep Learning and Federated Learning for Knee Osteoarthritis Using Knee Radiographs

MSc research project on deep-learning Kellgren–Lawrence (KL) grading of knee radiographs, evaluated under a
**pre-registered protocol** with patient-grouped cross-validation, multiple training seeds, patient-level bootstrap
confidence intervals, an independent external test set and a logged record of every deviation. The work was later
linked to the official Osteoarthritis Initiative (OAI) records to check labels, progression, fairness and
federated learning across the real OAI recruitment sites.

**Live demo:** [huggingface.co/spaces/ericlakshman/knee-oa-kl-grading](https://huggingface.co/spaces/ericlakshman/knee-oa-kl-grading)  
(The free Space sleeps when unused; the first visit may take a minute to wake it.)

> **Research prototype only. Not a medical device. Not for diagnosis or treatment.**

---

## Key findings

| Finding | Result |
|---|---|
| **Decoding can hide early OA** | Accuracy-tuned decision thresholds lowered KL1 recall by **17.8 percentage points** (95% CI −20.6 to −15.2) in **all 11 models**, with no gain in QWK. QWK-tuned thresholds improved both. The original model recognised only **4.1%** of KL1 knees on the test set. |
| **Final model (internal test, 1,656 images)** | Swin Transformer seed ensemble: **QWK 0.862** (95% CI 0.844–0.879), accuracy 71.3%, against 0.841 for the original model and 0.617 for a classical random-forest baseline. |
| **Federated learning** (4 simulated hospitals, 42 runs) | Cost about **0.04 QWK** under extreme label imbalance (non-inferiority not shown); FedNova most consistent; grade-balanced robust aggregation (RA-FL-bal) improved KL1 recall by **9.2 points** only when one hospital had noisy labels. |
| **Explainability** | Removing the pixels highlighted by Grad-CAM++ hurt the model more than removing random pixels in **87.5%** of images; about half of each map fell on the joint; federated and central models looked at the same regions (r = 0.81–0.83). |
| **External validation** (Mendeley, 1,361 images) | QWK fell to **0.668**; conformal coverage fell from **96% to 71%**; errors were a structured boundary shift (over-grading, KL1 rarely predicted). |
| **Repairing the drop** (exploratory) | Refitting grade boundaries on **50 labelled external images** raised QWK to about **0.77**; fine-tuning on **200 images** reached about **0.85**, at the cost of forgetting the original data. Label-free normalisation did not help. |
| **Privacy** (exploratory) | Secure aggregation hid individual hospital updates without changing the model; membership-inference AUC was **0.58** for central models and **0.50–0.54** for federated ones. |
| **OAI linkage** (exploratory) | Benchmark labels match the official OAI baseline readings for **99.4%** of 8,260 knees. Among knees graded KL0–1, the model's score predicted progression to KL≥2 within 48 months (**AUC 0.70**) and added a little beyond grade, age, sex and BMI in the development pool (**ΔAUC +0.016**, 95% CI 0.004–0.028). KL1 recall was lower for Black than for White participants (0.30 vs 0.44). |
| **Real-site federated learning** (exploratory) | With the **five real OAI recruitment sites** as clients, FedAvg, RA-FL-bal and FedNova reached validation QWK **0.78–0.79**; the real sites were milder than the simulated scenarios, and RA-FL-bal reduced to FedAvg because no site was unreliable. |

Pre-registered hypotheses: **H1** supported, **H1b** supported, **H2** not supported, **H3** not supported.

---

## Repository structure

```
├── README.md
├── PROTOCOL.md                 Pre-registered analysis plan and deviations log
├── .gitignore                  Keeps data, OAI files and model weights out of the repository
├── code/
│   ├── knee_oa_common.py       Shared, tested module (data, models, decoders, statistics, conformal, federated)
│   ├── test_common.py          Unit tests (44)
│   └── test_fl.py              Federated-learning unit tests (18)
├── notebooks/
│   ├── 01_development/         Original pipeline (notebooks 01–18)
│   └── 02_preregistered_evaluation/   The pre-registered study and follow-up analyses (B1–B13)
├── app/                        Gradio application (app.py, requirements.txt; no model weights)
├── paper/                      IEEE-format paper (LaTeX source, figures, PDF)
├── results/                    Summary tables (JSON/CSV) and figures
└── figures/                    Plots used in the paper
```

Results are saved under `track_a/` in the project folder; *Track A* was the working name for the pre-registered evaluation.

---

## Data

**No data are included in this repository.** Download them from their sources and respect their licences and terms.

| Dataset | Use | Source |
|---|---|---|
| Knee Osteoarthritis Dataset with Severity Grading (OAI-derived; Chen et al., 2019) | Development (6,604 images, 3,302 patients) and internal test (1,656 images, 828 patients) | [Kaggle](https://www.kaggle.com/datasets/shashwatwork/knee-osteoarthritis-dataset-with-severity) |
| Digital Knee X-ray Images (Gornale & Patravali, 2020) | External test only (1,361 images after pre-specified exclusions) | [Mendeley Data, doi:10.17632/t9ndx37v5h.1](https://doi.org/10.17632/t9ndx37v5h.1) |
| Osteoarthritis Initiative (OAI) public-use tables | Follow-up analyses only (B11, B13): central KL readings, enrolment site, sex, race, age, BMI | [NIH NDA – OAI](https://nda.nih.gov/oai/) (free registration and acceptance of the OAI data-use terms) |

**OAI data are not redistributed.** The OAI data-use terms do not allow sharing, so neither the OAI tables nor any
file derived from them at the participant level (such as the patient-to-site map `oai_sites.csv` written by B11) is
included. To reproduce B11 and B13, request OAI access, download *Complete Data – ASCII*, and unzip it into
`research_upgrade_v2/oai_raw/`.

Model weights (`.pt`) are not included because of their size.

---

## Reproducing the results

All notebooks run on Google Colab and read and write a Google Drive folder
`MyDrive/Knee_OA_Final_Project/research_upgrade_v2/`. Put `code/knee_oa_common.py` in its `code/` subfolder.
Notebooks are **resumable**: if Colab disconnects, rerun the same cell and it continues where it stopped.

**Order:** development notebooks 01–03 first (they create the patient-grouped folds and the seed-42 models), then:

| Step | Notebook | What it does | Paper section | Runtime |
|---|---|---|---|---|
| B1 | `B1_multiseed_cross_validation` | 3 architectures × seeds 43, 44 × 5 folds; QWK-selected ensemble | Architectures | GPU, 8–12 h |
| B2 | `B2_decoder_study` | Nested comparison of 5 decoders over 11 models (H1, H1b) | Decoders | CPU, minutes |
| B3 | `B3_federated_learning` | 5 methods × 3 scenarios × 3 seeds (H2) | Federated learning | GPU, 17–20 h |
| B4 | `B4_external_dataset_audit` | Pairing, exclusions, frozen crop rule (no model) | Data | CPU |
| B5 | `B5_final_evaluation` | Single disclosed test run; external evaluation; H3; prediction sets | Internal and external test | GPU, ~20 min |
| B6 | `B6_external_shift_recovery` | Few-shot recalibration, label-free normalisation (exploratory) | Exploratory: shift | GPU, ~15 min |
| B7 | `B7_privacy_analysis` | Secure aggregation, membership inference (exploratory) | Exploratory: privacy | GPU, ~15 min |
| B8 | `B8_fewshot_finetuning` | Few-shot fine-tuning vs recalibration (exploratory) | Exploratory: fine-tuning | GPU, ~1 h |
| B9 | `B9_paper_figures` | Redraws the paper figures from saved results | Figures | CPU |
| B10 | `B10_application` | Builds and tests the app | Application | ~20 min |
| B11 | `B11_oai_linkage` | Links images to OAI records: visit, labels, progression, sites, fairness (exploratory; needs OAI tables) | OAI linkage | CPU, ~15 min |
| B13 | `B13_real_site_fl` | Federated learning with the real OAI recruitment sites as clients (exploratory; needs B11) | Real-site FL | GPU, ~2 h |

A training run on the official OAI labels (planned as B12) was not needed: B11 showed that the benchmark labels
already match the official readings for 99.4% of knees.

Run the unit tests with `python -m pytest code/`.

---

## Application

**Try it online:** https://huggingface.co/spaces/ericlakshman/knee-oa-kl-grading (no installation needed). To run it locally instead, follow the steps below.

The Gradio app (`app/`) grades a single knee radiograph and shows:

- the predicted grade and a 90% prediction set (plausible range of grades)
- a Grad-CAM heatmap averaged over the ensemble
- a traffic-light reliability indicator and an early-OA (KL1) warning
- warnings for unfamiliar images (low resolution, two knees, colour, over-exposure, unusual brightness or uncertainty)
- **site calibration**: refit the grade boundaries and prediction-set threshold from 30–400 labelled local images
- a downloadable one-page PDF report

Run locally (Python 3.10–3.12):

```bash
cd app
python3 -m venv venv && source venv/bin/activate
python -m pip install -r requirements.txt
python app.py            # then open http://127.0.0.1:7860
```

Model files go in `app/models/convnext_tiny/` and `app/models/efficientnet_v2_s/` (`fold0.pt` … `fold4.pt`).
On Intel Macs, PyTorch 2.2 needs `python -m pip install "numpy<2"`.
The app uses the original ConvNeXt-T + EfficientNetV2-S ensemble; the paper's final model is the Swin-T ensemble.

---

## Methods at a glance

- **Leakage control:** patient-grouped splits verified by patient-ID and pixel-hash checks; nested fitting of all tuned post-processing; selection on out-of-fold or validation data only; external set prepared before any model was applied.
- **Statistics:** QWK primary endpoint; KL1 recall and macro-F1 secondary; 95% patient-level bootstrap CIs (2,000 resamples); paired bootstrap tests; Holm correction; non-inferiority margin 0.02 QWK.
- **Uncertainty:** ordinal adaptive prediction sets (conformal, α = 0.10), marginal and per-grade.
- **Federated learning:** Swin-T, 30 rounds; FedAvg, FedProx, FedNova, RA-FL-loss, RA-FL-bal; four simulated clients with Dirichlet label skew and a noisy-client scenario, plus five real OAI recruitment sites (follow-up).
- **Explainability:** Grad-CAM, Grad-CAM++, Integrated Gradients and attention rollout, tested by pixel deletion against random deletion.

---

## Limitations

Federated training was simulated on one machine (with artificial label partitions in the main study and real OAI
site partitions in the follow-up; all OAI sites shared one imaging protocol); one external dataset, whose two expert
gradings agree almost perfectly; no reader study and no clinician review of the heatmaps; the internal test set was
used twice (disclosed; the first result is reported unchanged); external confidence intervals are image-level; the
recalibration, fine-tuning, privacy, OAI-linkage and real-site analyses are exploratory.

---

## Acknowledgment

This work used data from the Osteoarthritis Initiative (OAI). The OAI is a public-private partnership comprised of
five contracts (N01-AR-2-2258; N01-AR-2-2259; N01-AR-2-2260; N01-AR-2-2261; N01-AR-2-2262) funded by the National
Institutes of Health, a branch of the Department of Health and Human Services, and conducted by the OAI Study
Investigators. Private funding partners include Merck Research Laboratories; Novartis Pharmaceuticals Corporation,
GlaxoSmithKline; and Pfizer, Inc. Private sector funding for the OAI is managed by the Foundation for the National
Institutes of Health. This repository was prepared using an OAI public use data set and does not necessarily reflect
the opinions or views of the OAI investigators, the NIH, or the private funding partners.

---

## Citation

```
Kamalendran, E. L. (2026). Explainable Deep Learning and Federated Learning for Knee Osteoarthritis
Using Knee Radiographs. MSc dissertation, Queen Mary University of London.
https://github.com/ericlakshman28/knee-osteoarthritis-ai-research
```

## Licence

To be added.
