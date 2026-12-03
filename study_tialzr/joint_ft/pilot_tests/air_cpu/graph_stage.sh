#!/bin/bash
set -eo pipefail
name=$1
export XDG_CACHE_HOME="$PWD/cache-$name" TORCHINDUCTOR_CACHE_DIR="$PWD/cache-$name/inductor" TRITON_HOME="$PWD/cache-$name/triton"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_HOME"
source_model=$("$ENV/bin/python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["model"])' "$R/accepted/$name-reference.json")
if [[ ! -s "$name-native.json" ]]; then
    DP_TRITON_INFER=0 "$ENV/bin/python" "$R/graph_check.py" "$name" native
fi
if [[ ! -s "$name-graph.pt2" ]]; then
    mkdir -p "$name-build"
    "$ENV/bin/dp" convert-backend --atomic-virial "$source_model" "$name-build/$name-graph.pt2" > "$name-convert-$SLURM_JOB_ID.log" 2>&1
    mv "$name-build/$name-graph.pt2" "$name-graph.pt2"
fi
"$ENV/bin/python" "$R/graph_check.py" "$name" accepted
