# Paper analyses

Scripts behind the preprint tables. They read the saved predictions (`work/evals/exp015_test`, `exp016_test`), the validation log of experiment 15 (`work/runs/exp015_raddino_728_final_abnormal/log.jsonl`) and `work/xai/exp015b/per_box.csv` from the server package; set `W` at the top of each script to that folder.

- `ci_thresholds.py`: AUC with bootstrap intervals; sensitivity and specificity on each test set at the thresholds fixed on validation (Wilson intervals); paired teacher-student AUC difference.
- `ci_balanced_xai.py`: intervals for the balanced point and specificity at 90% sensitivity; hit-rate intervals and paired comparisons of the explanation methods.
- `*_output.txt`: the output of the run on 24 Dec 2026.
