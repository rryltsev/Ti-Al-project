#!/usr/bin/env bash
# Run as root in the dedicated Ubuntu WSL2 distro.
set -euo pipefail
if [[ $EUID -ne 0 || $(uname -m) != x86_64 ]]; then
    echo "Run this script as root in x86_64 Ubuntu WSL2." >&2
    exit 1
fi

setup=/mnt/c/SCIENCE/CURRENT/Ti-Al-X/tialzr-v4-setup
source_project=/mnt/c/SCIENCE/CURRENT/Ti-Al-X/tialzr-v4-local
archive="$setup/cpython-3.13.18+20261208-x86_64-unknown-linux-gnu-install_only.tar.gz"
archive_hash=6e24eee2abe08fd5947b9ca12511eafdfc4bf26a78567e085c2e08cfd039d685
test -r "$archive"
printf '%s  %s\n' "$archive_hash" "$archive" | sha256sum --check --strict

exec 9>/run/lock/tialzr-v4-setup.lock
flock -n 9 || { echo "Another setup process is active." >&2; exit 1; }

if ! dpkg-query -W -f='${Status}\n' build-essential 2>/dev/null | grep -qx 'install ok installed'; then
    apt-get -o Acquire::Retries=3 update
    DEBIAN_FRONTEND=noninteractive apt-get -o Acquire::Retries=3 install -y --no-install-recommends build-essential
fi
g++ --version

if ! id tialzr >/dev/null 2>&1; then
    useradd --create-home --home-dir /home/tialzr --shell /bin/bash tialzr
fi
if [[ $(id -u tialzr) == 0 || $(getent passwd tialzr | cut -d: -f6) != /home/tialzr ]]; then
    echo "The existing tialzr account does not have the expected UID or home." >&2
    exit 1
fi

runuser -u tialzr -- env HOME=/home/tialzr PATH=/usr/local/bin:/usr/bin:/bin \
    PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 \
    /bin/bash -s -- "$setup" "$archive" "$source_project" <<'USER_SETUP'
set -euo pipefail
setup=$1
archive=$2
source_project=$3
cd "$HOME"
project="$HOME/tialzr-v4-local"
python_root="$HOME/.local/opt/cpython-3.13.18"
check_project() (
    cd "$1"
    printf '%s  %s\n' 1a7585d8a09824b48ab18ced2ed0551e7b84f8c0a1f41df8b807a7b306cd4b72 SHA256SUMS | sha256sum --check --strict
    sha256sum --check --strict SHA256SUMS
)
if [[ ! -e "$project" ]]; then
    test -r "$source_project/SHA256SUMS"
    stage=$(mktemp -d "$HOME/.tialzr-v4-local.XXXXXXXX")
    cp -R -- "$source_project/." "$stage/"
    check_project "$stage"
    mv -T -- "$stage" "$project"
fi
cd "$project"
check_project "$project"
if [[ ! -e "$python_root" ]]; then
    mkdir -p "$(dirname "$python_root")"
    stage=$(mktemp -d "$HOME/.local/opt/.cpython-3.13.18.XXXXXXXX")
    tar --extract --gzip --no-same-owner --strip-components=1 --file="$archive" --directory="$stage"
    "$stage/bin/python3.13" -V
    mv -T -- "$stage" "$python_root"
fi

base_python="$python_root/bin/python3.13"
"$base_python" -c 'import sys; assert sys.version_info[:3] == (3, 13, 18), sys.version'
if [[ ! -x .venv/bin/python ]]; then
    "$base_python" -m venv .venv
fi
export VIRTUAL_ENV="$project/.venv"
export PATH="$VIRTUAL_ENV/bin:$PATH"
python -c 'from pathlib import Path; import sys; assert sys.prefix != sys.base_prefix and Path(sys.base_prefix).resolve() == Path(sys.argv[1]).resolve(), (sys.prefix, sys.base_prefix)' "$python_root"
python run_local.py verify

wheelhouse="$setup/wheels-cpu"
(
    cd "$wheelhouse"
    printf '%s  %s\n' 2d2a3881e7fb8f73b231a15c0156a7f7b2d1bbc659fec073b7fc26a09ba5d05a SHA256SUMS \
        9739d6e9a622b96d99b39ddf7315837118785bf46c67a19d613e7e9a2b6f1c3e requirements-cpu.lock | sha256sum --check --strict
    sha256sum --check --strict SHA256SUMS
)
pip_cmd=(python -m pip --isolated --disable-pip-version-check)
"${pip_cmd[@]}" install --no-index --only-binary=:all: --find-links "$wheelhouse" \
    -r "$wheelhouse/requirements-cpu.lock" -r requirements.txt

"${pip_cmd[@]}" check
python -c 'import torch; assert torch.__version__ == "2.11.0+cpu" and torch.version.cuda is None, (torch.__version__, torch.version.cuda)'
python run_local.py doctor --device cpu --threads 8
echo "CPU environment verified at $project/.venv"
USER_SETUP
