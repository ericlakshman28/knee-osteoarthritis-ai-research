* Knee OA project - Stata check of the saved test predictions (internal test set, 1,656 knees, 828 patients)
* Put this file and knee_predictions_for_spss_stata.csv in the same folder, then: File > Change Working Directory,
* choose that folder, and run:  do knee_check_stata.do

import delimited "knee_predictions_for_spss_stata.csv", clear
label define kl 0 "KL0" 1 "KL1" 2 "KL2" 3 "KL3" 4 "KL4"
foreach v of varlist y_true pred_* {
    label values `v' kl
}

* 1. Confusion matrix (counts, then row percentages = recall per grade)
tab y_true pred_ensemble
tab y_true pred_ensemble, row nofreq

* 2. Quadratic weighted kappa (QWK) and linear weighted kappa
kap y_true pred_ensemble, wgt(w2) absolute
kap y_true pred_ensemble, wgt(w) absolute

* 3. Accuracy and KL1 recall
gen correct = y_true == pred_ensemble
summarize correct
summarize correct if y_true == 1

* 4. QWK for the other models
foreach m in fedavg ra_bal central_ref {
    display _n "Model: `m'"
    kap y_true pred_`m', wgt(w2) absolute
}

* 5. Patient-level bootstrap 95% CI for the ensemble QWK (resamples patients, keeping both knees together)
set seed 2026
bootstrap kappa=r(kappa), reps(2000) cluster(patient) nodots: kap y_true pred_ensemble, wgt(w2) absolute
estat bootstrap, percentile

* 6. Paired difference in KL1 recall: RA-FL-bal minus FedAvg, patient-level bootstrap
gen correct_rabal  = y_true == pred_ra_bal
gen correct_fedavg = y_true == pred_fedavg
capture program drop kl1diff
program kl1diff, rclass
    quietly summarize correct_rabal if y_true == 1
    local a = r(mean)
    quietly summarize correct_fedavg if y_true == 1
    return scalar diff = `a' - r(mean)
end
set seed 2026
bootstrap diff=r(diff), reps(2000) cluster(patient) nodots: kl1diff
estat bootstrap, percentile
