# When Accuracy Hides Early Disease: code and supporting material

Eric Lakshman Kamalendran (250733547), MSc Artificial Intelligence, Queen Mary University of London
Supervisor: Dr Saeid Pourroostaei Ardakani

This folder holds the code behind the write-up. It contains **code only**: no X-ray images, no dataset files, no OAI records and no trained model weights (see "What is not included").

- Live application: https://huggingface.co/spaces/ericlakshman/knee-oa-kl-grading
- Repository: https://github.com/ericlakshman28/knee-osteoarthritis-ai-research

## Folder guide

| Folder | What it holds | Write-up section |
|---|---|---|
| `protocol/` | The pre-registered analysis plan (frozen 16 November 2026), with hypotheses, endpoints, selection rules and the deviations log | Methods B; Appendix A |
| `1_main_study/development/` | Notebooks 01 to 18: data audit and patient-grouped folds, classical baseline, architecture benchmark and pre-processing ablation, Grad-CAM, first federated experiments, Cleanlab label audit, uncertainty and conformal prediction for the original model, KL1 error analysis, internal audit | Methods B; Appendix A |
| `1_main_study/preregistered_study/` | The pre-registered study: T1B multi-seed cross-validation, T1C decoder study (H1, H1b), T1D federated learning (H2), T1D0 OAI site linkage, T1E external dataset audit, T1F single disclosed test run (H3), T1H external repair, T1I privacy, OAI linkage, real-site federated learning | Methods C to G; Results; Appendices B to F |
| `2_teifnet/` | TEIFNet (Two-view Early-OA Integrated Fusion Network): `teifnet.py` holds all versions (v2, v3 and their single-view controls); notebooks for v2, the external test and gate analysis, and v3 | Methods D; Results G |
| `3_federated_real/` | Real federated run on three machines: shared code, server notebook and hospital notebook | Appendix B, Fig. 6 |
| `4_verification/` | Independent recomputation of the headline metrics in R, MATLAB, SPSS and Stata, plus the R reliability analyses and ggplot2 figures | Methods G (Reproducibility); Appendix E |
| `5_app/web/` | Gradio application deployed on Hugging Face (knee check, Grad-CAM, prediction sets, traffic light, site calibration, AI assistant) | Methods F |
| `5_app/offline/` | Offline desktop version (Tkinter, no browser): runs the same application code locally | Methods F |
| `5_app/notebooks/` | Colab notebooks used to build, test and publish the application | Methods F |
| `6_edge/` | ONNX export, INT8 quantisation, benchmark and Raspberry Pi package | Appendix H |
| `7_results/development/` | Summary results and charts from the development stage: architecture benchmark, pre-processing ablation, first federated experiments, explainability faithfulness, original model's internal test | Appendix A |
| `7_results/preregistered/` | Summary results and charts from the pre-registered study, one folder per step: 1B multi-seed cross-validation, 1C decoder study, 1D federated learning, 1E external audit, 1F final test, 1H external repair, 1I privacy, 1K fine-tuning, 1L OAI linkage, 1M real-site federated learning, and the R/MATLAB/Python cross-check outputs | Results; Appendices B to F |

## How to run

The notebooks were written for Google Colab with a GPU runtime and Google Drive mounted. Each notebook states the folders it expects at the top. Splits are fixed and SHA-256 checksummed, seeds are fixed, and predictions are saved, so tables and figures can be recreated from saved predictions without retraining.

- Notebook outputs have been cleared to keep the folder small and to avoid embedding dataset images.
- `4_verification/export_predictions.py` writes the saved predictions to CSV for the R, MATLAB, SPSS and Stata scripts.
- `5_app/offline/READ ME FIRST.txt` explains how to start the desktop application.
- `6_edge/pi_benchmark.py --table` reproduces the edge benchmark on any CPU.

## Data needed (not included)

1. **Kaggle knee OA severity dataset** (Chen et al., 2019; shashwatwork, 2026): https://www.kaggle.com/datasets/shashwatwork/knee-osteoarthritis-dataset-with-severity
2. **Digital Knee X-ray Images** (Gornale and Patravali, 2020), Mendeley Data, doi: 10.17632/t9ndx37v5h.1
3. **Osteoarthritis Initiative (OAI) public-use tables**, available to registered users at https://nda.nih.gov/oai under the OAI data use terms (used only for the exploratory linkage analyses).

## What is not included, and why

- **Images and dataset files**: redistributing them would break the providers' terms.
- **OAI tables and any per-patient or per-image rows**: protected by the OAI data use terms.
- **Trained model weights** (`.pt`, `.pth`, `.onnx`, `.joblib`): large, and derived from licensed data.
- **Tokens and keys**: the application reads its Hugging Face token from the `HF_TOKEN` environment variable; none is stored in the code.

## Note on versions

Some notebooks exist in several working copies on my Drive. For each step I have included the version that was actually run (the most complete one).
