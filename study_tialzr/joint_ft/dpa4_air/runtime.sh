#!/bin/bash
# Source from job.sbatch after the selected run owner has been verified.
case "$(id -un)" in
  u2626)
    source /misc/home4/u2626/SOFT/anaconda3/bin/activate ase_deepmd_fit_dp4
    AIR_ROOT=/misc/home6/u2626/ml_models/deepmd/dpa4
    PRE="$AIR_ROOT/models/DPA4-Air-OMat24-v20260805.pt"
    AIR_CONFIG="$AIR_ROOT/configs/DPA4-Air-OMat24-v20260805.json"
    PRE_EXPORT=/misc/home6/u2626/tial-fm-panel-20261203-air-01/job-21040084/air-t2.pt2
    if [[ -f "$PRE_EXPORT" ]]; then
      echo "c4f53a2c37923c96d4f19c6aa965b220c6aeb1776ee649a47d5aff6a71a4f42a  $PRE_EXPORT" | sha256sum -c -
    fi
    ;;
  *)
    echo "No verified DPA4-Air environment and source weights for $(id -un)" >&2
    exit 1
    ;;
esac
