#!/usr/bin/env bash
# Regenerates constraints.txt: the exact version of every package (direct and
# transitive) that install.sh and install.bat install, for every supported Python
# version on Windows and Linux.
#
# Versions already in constraints.txt are kept wherever they still satisfy
# setup.py, so editing a range in setup.py only moves the packages it has to.
# To move one package:     scripts/update_constraints.sh --upgrade-package torch
# To move everything:      scripts/update_constraints.sh --upgrade
# Test an install with the new file before committing it.
#
# Needs uv (https://docs.astral.sh/uv/): pip install uv
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_dir"

# install.bat installs wmi on its own before the package.
extra="$(mktemp)"
trap 'rm -f "$extra"' EXIT
echo 'wmi; sys_platform == "win32"' > "$extra"

# optimum-intel is pinned to a git commit in setup.py, and pip does not accept
# a git URL in a constraints file, so it is left out here.
# --torch-backend cpu pins the CPU-only torch and torchvision builds (+cpu) from the
# PyTorch index. PyPI's Linux torch pulls in ~4 GB of NVIDIA CUDA libraries that
# these OpenVINO plugins never use. The installers fetch those two from that index.
uv pip compile setup.py "$extra" \
    --universal \
    --torch-backend cpu \
    --python-version 3.11 \
    --no-emit-package optimum-intel \
    --no-annotate \
    --custom-compile-command "scripts/update_constraints.sh" \
    -o constraints.txt \
    "$@"
