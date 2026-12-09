source "$(dirname "${BASH_SOURCE[0]}")/bin/activate"
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
export LIBRARY_PATH="/usr/lib/wsl/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export TRITON_PTXAS_PATH="$CUDA_HOME/bin/ptxas"
