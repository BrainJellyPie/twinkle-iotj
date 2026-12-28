#!/usr/bin/env bash
# All computations of the paper in order. usage: bash run_all.sh [prepare|features|train|compare|analyse|tables|figures ...]   without arguments every stage runs
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${PYTHON:-python3}
SEVEN="wall do3 rip bed rpi i5300 asus"; EIGHT="$SEVEN intel"
window() { case $1 in rpi) echo 2.9 0 ;; i5300) echo 4 4 ;; c_i5300) echo 4 8 ;; *) echo 4 0 ;; esac; }      # length and hop in seconds, hop 0 = length

prepare() {                                                              # data/raw -> data/common
  for d in $EIGHT heldout; do $PY twinkle/prep.py $d; done
}
features() {                                                             # data/common -> data/feat
  for d in $EIGHT c_tp c_asus c_i5300; do $PY twinkle/features.py $d $(window $d); done
  for v in none diag; do for d in $EIGHT; do $PY twinkle/features.py $d $(window $d) $v; done; done
}
train() {                                                                # synthetic windows -> data/sim, detectors -> data/models
  $PY twinkle/gen.py 36000 71 train_a; $PY twinkle/gen.py 36000 72 train_b
  for s in 0 1 2; do $PY twinkle/train.py $s twinkle; done
  $PY twinkle/train.py 0 nolevel train_a,train_b 0
  for v in none diag; do TW_WHITEN=$v $PY twinkle/gen.py 36000 81 ${v}_a; TW_WHITEN=$v $PY twinkle/gen.py 36000 82 ${v}_b; $PY twinkle/train.py 0 $v ${v}_a,${v}_b; done
  TW_CHIP=0 $PY twinkle/gen.py 36000 91 nochip_a; TW_CHIP=0 $PY twinkle/gen.py 36000 92 nochip_b; $PY twinkle/train.py 0 nochip nochip_a,nochip_b
  $PY analysis/synth_grid.py 32000 11 grid_a; $PY analysis/synth_grid.py 32000 12 grid_b
}
compare() {                                                              # scores of every method -> data/scores
  $PY twinkle/classical.py
  for d in $EIGHT; do $PY twinkle/baselines.py $d 0 MLP,LeNet,GRU,BiLSTM,CNN+GRU,TCN,ResNet,tta:AdaBN,tta:TENT,tta:T3A,dg:DANN,dg:CORAL,dg:MixStyle,raw:ResNet,ViT,spec; done
  for s in 1 2; do
    for d in $SEVEN; do $PY twinkle/baselines.py $d $s ResNet,CNN+GRU,spec; done
    for d in $EIGHT; do $PY twinkle/baselines.py $d $s LeNet,tta:AdaBN,tta:TENT,tta:T3A; done
  done
  for d in $SEVEN; do $PY twinkle/baselines.py $d 0 LeNet,ViT intel; done
  $PY twinkle/collect.py
}
analyse() {                                                              # further experiments -> results/*.json, results/*.npy
  $PY analysis/absolute.py; $PY analysis/synth_nets.py LeNet; $PY analysis/heldout.py
  for d in $EIGHT; do $PY analysis/all_windows.py $d; done
  for d in $SEVEN; do $PY analysis/reference.py $d; $PY analysis/reference_split.py $d; $PY analysis/settings.py $d; $PY analysis/rate.py $d; $PY twinkle/inject.py $d; done
  for d in wall rip bed rpi i5300 asus; do $PY analysis/inject_real.py $d; done
}
tables() {                                                               # results/tables/*.tex and the numbers behind the figures
  for f in data_table main_tables thresholds heldout_table limits alarm_rules all_eval extra_tables clusters; do $PY analysis/$f.py; done
  for f in text_numbers walk_duration slow_fluctuation packet_pairs without_intel; do $PY analysis/$f.py; done                                  # single numbers quoted in the text, printed only
  $PY twinkle/cost.py
}
figures() {                                                              # results/figures/*.pdf
  $PY figures/figdata_spectra.py; $PY figures/figdata_timeline.py; $PY figures/make_figures.py
}

for stage in "${@:-prepare features train compare analyse tables figures}"; do for s in $stage; do echo "== $s"; $s; done; done
