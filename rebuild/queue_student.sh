#!/bin/bash
# Student models distilled from experiment 15 (teacher). Waits for the test evaluation job, then runs unattended.
cd /work
while [ ! -f /work/evals/t15.done ]; do sleep 20; done
T=/work/runs/exp015_raddino_728_final_abnormal/best.pt
mkdir -p /work/evals/exp015_train
python rebuild/train.py $(cat /work/args15.txt) --evalonly 1 --init $T --eval train --out /work/evals/exp015_train > /work/evals/train15.log 2>&1 || { touch /work/runs/q16.fail; exit 1; }
python rebuild/distill_meta.py /data/all_meta_final.csv /work/evals/exp015_train /data/all_meta_distill.csv 0.5 > /work/evals/distill_meta.log 2>&1 || { touch /work/runs/q16.fail; exit 1; }
S="--meta /data/all_meta_distill.csv --img /data --model hf:facebook/dinov2-small --head query --head_lr 10 --lr 5e-5 --drop 0.1 --loss bce --rep tb=20,vindr=4"
python rebuild/train.py $S --size 518 --bs 32 --epochs 1 --limit 256 --out /work/runs/smoke16 > /work/runs/smoke16.log 2>&1 || { touch /work/runs/q16.fail; exit 1; }
python rebuild/train.py $S --size 518 --bs 32 --epochs 6 --out /work/runs/exp016_student_dinov2s_518 > /work/runs/exp016.log 2>&1
python rebuild/train.py $S --size 728 --bs 16 --epochs 5 --out /work/runs/exp017_student_dinov2s_728 > /work/runs/exp017.log 2>&1
for e in exp016_student_dinov2s_518:518 exp017_student_dinov2s_728:728; do
  n=${e%%:*}; s=${e##*:}
  /work/cvenv/bin/python rebuild/export_coreml.py /work/runs/$n/best.pt /work/phone/medscan_$n.mlpackage $s > /work/phone/export_$n.log 2>&1
done
touch /work/runs/q16.done
