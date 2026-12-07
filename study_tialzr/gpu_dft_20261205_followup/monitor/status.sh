#!/bin/bash
# Read-only. Run on a UMT login node, including from a fresh SSH session.
set -eu
cd "$(dirname "$0")/.."
job=$(python3 -c 'import json; print(json.load(open("submission.01.receipt.json"))["job_id"])')
sacct -nPX -j "$job" -o 'JobIDRaw,State%28,Start,End,Elapsed,Timelimit,AllocTRES%130'
if [[ -s reports/latest.txt ]]; then
    cat reports/latest.txt
else
    squeue --start -j "$job" || true
    printf 'The first case report is written upon worker start. Hourly history: %s/reports/hourly.jsonl\n' "$PWD"
fi
