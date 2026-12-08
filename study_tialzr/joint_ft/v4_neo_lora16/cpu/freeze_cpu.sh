#!/bin/bash
# Caller holds the stage lock. Compilation and numerical acceptance are separate.
freeze_cpu() {
    local source_pt=$1 target_pt2=$2 name=$3
    local proof="$R/selection/$name-freeze.sha256"
    local staging="$R/selection/$name-$SLURM_JOB_ID.pending.pt2"
    local log="$R/selection/$name-freeze-$SLURM_JOB_ID.log"
    [[ "$DEVICE" == cpu && -z "$CUDA_VISIBLE_DEVICES" && "$DP_CUDA_INFER" == 0 &&
       "$DP_TRITON_INFER" == 2 && "$DP_TF32_INFER" == 0 && "$DP_AMP_INFER" == 0 ]] ||
        { echo "Unexpected CPU freeze flags" >&2; return 1; }
    if [[ -e "$target_pt2" ]]; then
        sha256sum -c "$proof" || return 1
        return 0
    fi
    echo "$(date -Is) CPU AOTInductor freeze with DP_TRITON_INFER=2: $source_pt -> $target_pt2"
    timeout --kill-after=60s 65m dp --pt freeze -c "$source_pt" -o "$staging" > "$log" 2>&1 ||
        { tail -40 "$log" >&2; return 1; }
    test -s "$staging" || return 1
    local src_digest dst_digest
    src_digest=$(sha256sum "$source_pt") || return 1
    dst_digest=$(sha256sum "$staging") || return 1
    printf '%s\n%s  %s\n' "$src_digest" "${dst_digest%% *}" "$target_pt2" > "$proof.pending" || return 1
    mv "$proof.pending" "$proof" && mv "$staging" "$target_pt2" && sha256sum -c "$proof"
}
