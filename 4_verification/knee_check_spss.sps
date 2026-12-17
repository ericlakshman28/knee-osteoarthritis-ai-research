* Knee OA project - SPSS check of the saved test predictions (internal test set, 1,656 knees, 828 patients).
* Step 1: open the data with File > Import Data > CSV Data... > knee_predictions_for_spss_stata.csv (keep the defaults).
* Step 2: run this whole file: Run > All.
* Step 3: weighted kappa is done from the menu (see the guide): Analyze > Scale > Weighted Kappa.

VALUE LABELS y_true pred_ensemble pred_fedavg pred_ra_bal pred_central_ref
  0 'KL0' 1 'KL1' 2 'KL2' 3 'KL3' 4 'KL4'.

* Confusion matrix of true grade (rows) by predicted grade (columns), with row percentages = recall per grade.
CROSSTABS
  /TABLES=y_true BY pred_ensemble
  /CELLS=COUNT ROW
  /STATISTICS=KAPPA.

* Accuracy and KL1 recall.
COMPUTE correct = (y_true = pred_ensemble).
VALUE LABELS correct 0 'wrong' 1 'correct'.
EXECUTE.
FREQUENCIES VARIABLES=correct.

TEMPORARY.
SELECT IF (y_true = 1).
FREQUENCIES VARIABLES=correct.
