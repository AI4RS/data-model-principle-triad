#!/bin/bash
# Runs the jobs in jobs.txt (model seed exclude-country|- bolivia-fold|-1) in order, re-reading the list after each job.
# Skips finished jobs and jobs another runner holds (lock directory with a live PID). Stops starting new jobs after
# GUARD minutes (default 88), so that a time limit on the session does not cut a job short. Usage: run_all.sh NAME [GUARD_MIN]
# DATA, OUT and VIT_WEIGHTS can be set in the environment; by default they sit in the repository root.
S=$(cd "$(dirname "$0")/.." && pwd); cd $S/scripts
DATA=${DATA:-$S/data}; OUT=${OUT:-$S/out}; mkdir -p $OUT/locks
export NTHREADS=${NTHREADS:-2} VIT_WEIGHTS=${VIT_WEIGHTS:-$S/vit_weights/S_16-i21k-300ep-lr_0.001-aug_light1-wd_0.03-do_0.0-sd_0.0.npz}
L=$OUT/runner_$1.log; T0=$(date +%s); GUARD=${2:-88}
while true; do
  ran=0
  while read -r model seed excl bfold; do
    [ -z "$model" ] && continue; [[ "$model" == \#* ]] && continue
    tag="${model}_s${seed}"; [ "$excl" != "-" ] && tag="${tag}_loco_${excl}"; [ "$bfold" -ge 0 ] && tag="${tag}_bfold${bfold}"
    [ -f $OUT/${tag}_chips.csv ] && continue; [ -f $OUT/locks/${tag}.failed ] && continue
    if ! mkdir $OUT/locks/$tag 2>/dev/null; then
      pid=$(cat $OUT/locks/$tag/pid 2>/dev/null); { [ -z "$pid" ] || kill -0 $pid 2>/dev/null; } && continue
      rm -rf $OUT/locks/$tag; mkdir $OUT/locks/$tag 2>/dev/null || continue
    fi
    el=$(( ($(date +%s) - T0) / 60 ))
    if [ $el -ge $GUARD ]; then rm -rf $OUT/locks/$tag; echo "$(date -u +%H:%M) $1 guard stop after $el min" >> $L; exit 0; fi
    echo $$ > $OUT/locks/$tag/pid
    echo "$(date -u +%H:%M) $1 start $tag" >> $L
    if python3 -I train_seg.py $model "$DATA" "$OUT" $seed 40 $excl $bfold >> $L 2>&1; then
      echo "$(date -u +%H:%M) $1 end $tag" >> $L
    else echo "$(date -u +%H:%M) $1 FAILED $tag" >> $L; touch $OUT/locks/${tag}.failed; fi
    rm -rf $OUT/locks/$tag; ran=1; break
  done < $S/scripts/jobs.txt
  [ $ran -eq 0 ] && { echo "$(date -u +%H:%M) $1 ALLDONE" >> $L; exit 0; }
done
