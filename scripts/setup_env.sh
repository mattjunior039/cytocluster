#!/usr/bin/env bash
# One-time environment setup. Do NOT run this on the submit node: submit it as a batch job instead:
#   sbatch slurm/setup_env.sbatch                         # build (reuses an existing env)
#   sbatch --export=ALL,REBUILD=1 slurm/setup_env.sbatch  # delete the env and build from scratch
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
export CC_NO_ACTIVATE=1
source "$HERE/slurm/common.sh"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu126}"   # cu126 covers V100 through H200
TORCH_PIN="${TORCH_PIN:-torch==2.14.1 torchvision==0.29.1}"

if ! cc_conda_init; then
  echo "No conda found; installing Miniforge to $ROOT/miniforge3"
  curl -fsSL -o /tmp/miniforge_$$.sh \
    "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh"
  bash /tmp/miniforge_$$.sh -b -p "$ROOT/miniforge3"; rm -f /tmp/miniforge_$$.sh
  source "$ROOT/miniforge3/etc/profile.d/conda.sh"
fi
if [[ "${REBUILD:-0}" == 1 && -d "$CYTOCLUSTER_ENV" ]]; then
  echo "REBUILD=1: removing $CYTOCLUSTER_ENV"
  rm -rf "$CYTOCLUSTER_ENV"
fi
if [[ ! -d "$CYTOCLUSTER_ENV" ]]; then
  conda env create -p "$CYTOCLUSTER_ENV" -f "$HERE/envs/environment.yml"
fi
set +u; conda activate "$CYTOCLUSTER_ENV"; set -u
export PIP_NO_CACHE_DIR=1
python -m pip install -U pip
# shellcheck disable=SC2086
python -m pip install $TORCH_PIN --index-url "$TORCH_INDEX"
python -m pip install -e "$HERE[all,dev]" -c "$HERE/envs/constraints.txt"
# CONCH v1 is not on PyPI
python -m pip install "git+https://github.com/Mahmoodlab/CONCH.git" -c "$HERE/envs/constraints.txt" \
  || echo "CONCH install failed (optional)"
python -m pip check || echo "WARNING: pip check reported conflicts (see above)"

echo "--- import checks"
python - <<'PY'
import numpy as np, torch, faiss, openslide, leidenalg, timm, sklearn, pandas
print("numpy", np.__version__, "| torch", torch.__version__, "cuda", torch.version.cuda,
      "| faiss", faiss.__version__, "| openslide", openslide.__library_version__, "| pandas", pandas.__version__)
assert np.__version__.startswith("2."), "unexpected numpy"
x = np.random.rand(1000, 16).astype("float32")
idx = faiss.IndexFlatIP(16); idx.add(x); idx.search(x, 5)
print("faiss + torch coexist ok")
PY
cytocluster info

# Pre-download gated foundation-model weights into $HF_HOME (token file: see docs/CLUSTER.md)
python - <<'PY'
from huggingface_hub import snapshot_download, whoami
try:
    print("HF user:", whoami()["name"])
except Exception as e:
    raise SystemExit(f"HF token not usable ({type(e).__name__}); fix ~/.cache/huggingface/token and rerun")
failed = []
for repo in ["MahmoodLab/UNI2-h", "paige-ai/Virchow2", "MahmoodLab/CONCH"]:
    try:
        print(repo, "->", snapshot_download(repo))
    except Exception as e:
        failed.append(repo); print(repo, "FAILED:", type(e).__name__, str(e)[:200])
if failed:
    raise SystemExit(f"weight download failed: {failed}")
PY
echo "setup done"
