#!/bin/bash
set -eo pipefail
worker=$1
export XDG_CACHE_HOME="$OUT/cache-$worker" TORCHINDUCTOR_CACHE_DIR="$OUT/cache-$worker/inductor" TRITON_HOME="$OUT/cache-$worker/triton"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_HOME"
source "$R/runtime.sh"
for step in $(seq $((500 + 500 * worker)) 1000 5000); do
    mkdir "$OUT/step-$step"
    cd "$OUT/step-$step"
    ckpt="$TRAIN/checkpoints/model.ckpt-$step.pt"
    sha256sum "$ckpt" >source.sha256
    "$ENV/bin/python" -c 'import torch,sys; p=torch.load(sys.argv[1], map_location="cpu", weights_only=True); m=p["model"]; assert m["_extra_state"]["train_infos"]["step"] == int(sys.argv[2]) and p["optimizer"]["state"]; torch.save(m,"native.pt")' "$ckpt" "$step"
    # Keep AOTInductor's basename-derived prefix distinct from DeepMD's model/extra.
    "$ENV/bin/dp" --pt-expt freeze -c native.pt -o step500.pt2 >freeze.log 2>&1
    mv step500.pt2 model.pt2
    "$ENV/bin/python" "$R/score.py" accept native.pt model.pt2 "$R/train.extxyz" acceptance.json >accept.log 2>&1
    "$ENV/bin/python" "$R/score.py" score model.pt2 acceptance.json "$R/validation.extxyz" validation.jsonl >validation.log 2>&1
    test "$(wc -l <validation.jsonl)" = 51
    echo "Completed step $step" 
done
