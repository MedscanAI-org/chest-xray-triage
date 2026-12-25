# Rebuild experiments: which code and which settings produced each run

All runs use one script, `rebuild/train.py`; every variation is a flag. Results and readings are in the project log (`Model-rebuild-log.md`).
The commands for runs 15 to 17 are copied from the files that ran them. The commands for runs 1 to 14 are reconstructed from the log; the exact
arguments of every run are stored in its `config.json` (run folder, Databricks run, and the result package).

Common form: `python rebuild/train.py --out /work/runs/<run> <flags>`

| # | Variation | Flags |
|---|---|---|
| 1 | Patient-level baseline, EfficientNet-B4, 380 px, NIH | `--meta /data/nih_meta.csv --img /data/nih512 --model efficientnet_b4 --size 380 --bs 48 --epochs 8 --lr 2e-4 --clahe 1 --loss focal` |
| 2 | Same at 512 px | as 1 with `--size 512 --bs 24 --lr 1e-4` |
| 3 | RAD-DINO backbone, 518 px | `--model hf:microsoft/rad-dino --size 518 --bs 16 --epochs 6 --lr 2e-5 --head_lr 20 --drop 0.1 --loss focal` |
| 4 | Lower rate, fewer epochs | as 3 with `--lr 1e-5 --epochs 3` |
| 5 | NIH + CheXpert (stopped) | as 3 with `--meta /data/all_meta.csv --img /data --epochs 3` |
| 6 | NIH + CheXpert + tuberculosis | as 3 with `--meta /data/all_meta_tb.csv --img /data --epochs 3 --rep tb=20` |
| 7 | May 2026 recipe (prepared, not run) | `--model may_b4 --loss may --sampler may --sched may --ema 0 --size 380 --bs 48 --lr 1e-4 --wd 1e-4` |
| 8 | Asymmetric loss | as 4 with `--loss asl` |
| 9 | Class-specific attention head | as 4 with `--head query` |
| 10 | Layer-wise learning-rate decay | as 4 with `--lld 0.75 --lr 3e-5 --head_lr 7` |
| 11 | Four datasets, attention head, 518 px | `--meta /data/all_meta_vd.csv --img /data --model hf:microsoft/rad-dino --size 518 --head query --head_lr 10 --lr 2e-5 --drop 0.1 --loss focal --rep tb=20,vindr=4 --bs 16 --epochs 2` |
| 12 | Same at 728 px | as 11 with `--meta /data/all_meta_vd768.csv --size 728 --bs 12` |
| 13 | VinDr alone | as 11 with `--meta /data/meta_vindr_train_only.csv --ema 0.999` |
| 14 | Run 11's model fine-tuned on VinDr | as 13 with `--init /work/runs/<run 11>/best.pt --lr 1e-5` |
| 15 | Final model (teacher): four datasets, 728 px, trained Abnormal output | `--meta /data/all_meta_final.csv --img /data --model hf:microsoft/rad-dino --size 728 --head query --head_lr 10 --lr 2e-5 --drop 0.1 --loss focal --rep tb=20,vindr=4 --bs 12 --epochs 2` |
| 16 | Student, DINOv2 small, 518 px | `--meta /data/all_meta_distill.csv --img /data --model hf:facebook/dinov2-small --head query --head_lr 10 --lr 5e-5 --drop 0.1 --loss bce --rep tb=20,vindr=4 --size 518 --bs 32 --epochs 6` |
| 17 | Student, DINOv2 small, 728 px | as 16 with `--size 728 --bs 16 --epochs 5` |

## Scripts

| Step | Script |
|---|---|
| Data preparation | `prep_nih.py`, `prep_nih768.py`, `prep_chexpert.py`, `prep_tb.py`, `prep_vindr.py`, `add_abnormal.py` |
| Training and evaluation | `train.py` (`--evalonly 1 --init <best.pt> --eval val|test|train` scores a saved model) |
| How `train.py` grew | `patch_hf.py`, `patch_mask.py`, `patch_rep.py`, `patch_may.py`, `patch_tweaks.py`, `patch_lld.py`, `patch_init.py`, `patch_evalonly.py` (each patch is one commit) |
| Normal or not normal from finding outputs | `abnormal_score.py` |
| Student models | `distill_meta.py` (soft targets from the teacher), `queue_student.sh`, `queue_student_test.sh` |
| Phone export | `export_coreml.py` |
| Result upload | `log_to_databricks.py` |

## Models

| Model | Run folder | Phone file |
|---|---|---|
| Teacher (final model) | `exp015_raddino_728_final_abnormal` | `medscan_exp015_728.mlpackage` |
| Student, 518 px | `exp016_student_dinov2s_518` | `medscan_exp016_student_dinov2s_518.mlpackage` |
| Student, 728 px | `exp017_student_dinov2s_728` | `medscan_exp017_student_dinov2s_728.mlpackage` |

Model files are not stored in this repository (GitHub refuses files over 100 MB). They are in Databricks (`XRAY_CLASSIFIER_REBUILD`) and in the result package.
