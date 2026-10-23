#!/usr/bin/env bash
# One-time environment setup. Do NOT run this on the submit node: submit it as a batch job instead:
#   sbatch slurm/setup_env.sbatch
# (or run it inside an interactive job: srun --cpus-per-task=8 --mem=32G --time=3:00:00 --pty bash)
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
export CC_NO_ACTIVATE=1
source "$HERE/slurm/common.sh"

if ! cc_conda_init; then
  echo "No conda found; installing Miniforge to $ROOT/miniforge3"
  curl -fsSL -o /tmp/miniforge_$$.sh \
    "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh"
  bash /tmp/miniforge_$$.sh -b -p "$ROOT/miniforge3"; rm -f /tmp/miniforge_$$.sh
  source "$ROOT/miniforge3/etc/profile.d/conda.sh"
fi
if [[ ! -d "$CYTOCLUSTER_ENV" ]]; then
  conda env create -p "$CYTOCLUSTER_ENV" -f "$HERE/envs/environment.yml"
fi
set +u; conda activate "$CYTOCLUSTER_ENV"; set -u
pip install -e "$HERE[all,dev]"
# CONCH v1 is not on PyPI
pip install "git+https://github.com/Mahmoodlab/CONCH.git" || echo "CONCH install failed (optional)"
python -c "import torch; print('torch', torch.__version__, 'cuda build', torch.version.cuda)"
# torch and faiss each bundle an OpenMP runtime; make sure they coexist (set CYTOCLUSTER_FAISS=0 to fall back to sklearn)
python -c "import torch, faiss, numpy as np; x=np.random.rand(1000,16).astype('float32'); i=faiss.IndexFlatIP(16); i.add(x); i.search(x,5); print('faiss ok', faiss.__version__)" \
  || echo "WARNING: faiss failed alongside torch; export CYTOCLUSTER_FAISS=0"
cytocluster info

# Pre-download gated foundation-model weights into $HF_HOME (needs the token file; see docs/HPC.md §0)
if [[ -s "$HF_TOKEN_PATH" ]]; then
  python - <<'PY'
from huggingface_hub import snapshot_download
for repo in ["MahmoodLab/UNI2-h", "paige-ai/Virchow2", "MahmoodLab/CONCH"]:
    try:
        print(repo, "->", snapshot_download(repo))
    except Exception as e:
        print(repo, "FAILED:", type(e).__name__, str(e)[:200])
PY
else
  echo "No HF token at $HF_TOKEN_PATH; skipping gated weight download"
fi
echo "setup done"
