#!/bin/bash
# Step 7 on Gemma 3 270M: same cases (rates from step 6, x1), raw and with 64-bit ECC -> /quality/cases_all_g3{,_ecc64}
[ -x "$HOME/modal-venv/bin/modal" ] && export PATH="$HOME/modal-venv/bin:$PATH"
cd ~/3D-STARR || exit 1
APP=stack3d/modal_app/starr.py
MODEL=google/gemma-3-270m-it
set -e
CFG="C,D,E,F,G,interleaved+per_layer_relaxed,all_kv_cold+per_layer_relaxed"
for P in global_kv_hot_local_random local_kv_hot_global_random; do for S in 0 1 2; do CFG="$CFG,${P}_s${S}+per_layer_relaxed"; done; done
echo "== 1. cases (grid.csv for the two Gemma 3 runs)"
for N in cases_all_g3 cases_all_g3_ecc64; do
  modal run $APP::cpu --cmd "python stack3d/quality/quality_grid.py cases --step6 /data/runs/controller/cal3_chat_v3 --designs '^(N04_kz1p5_h5000|N08_kz3_h10000)$' --phases decode --configs '$CFG' --pessimism 1 --out /data/runs/quality/$N" 2>&1 | grep -E "cases,|^  |rror"
done
echo "== 2. quality on $MODEL, 4 shards x 2"
for I in 0 1 2 3; do
  modal run --detach $APP::quality --name cases_all_g3 --args "--task_id $I --num_tasks 4 --model $MODEL" 2>&1 | grep -E "View run|rror"
  modal run --detach $APP::quality --name cases_all_g3_ecc64 --args "--task_id $I --num_tasks 4 --ecc 64 --model $MODEL" 2>&1 | grep -E "View run|rror"
done
echo "launched. When 'modal app list | head -12' shows no ephemeral starr apps, run: bash ~/3D-STARR/.temp/step7_g3_summarize.sh"
