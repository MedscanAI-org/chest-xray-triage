#!/bin/bash
# One-time test evaluation of the two student models, after the student queue has finished.
cd /work
while [ ! -f /work/runs/q16.done ]; do sleep 30; done
S="--meta /data/all_meta_distill.csv --img /data --model hf:facebook/dinov2-small --head query --drop 0.1"
mkdir -p /work/evals/exp016_test /work/evals/exp017_test
python rebuild/train.py $S --size 518 --bs 32 --evalonly 1 --init /work/runs/exp016_student_dinov2s_518/best.pt --eval test --out /work/evals/exp016_test > /work/evals/test16.log 2>&1
python rebuild/train.py $S --size 728 --bs 16 --evalonly 1 --init /work/runs/exp017_student_dinov2s_728/best.pt --eval test --out /work/evals/exp017_test > /work/evals/test17.log 2>&1
touch /work/evals/q18.done
