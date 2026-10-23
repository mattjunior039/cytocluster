#!/usr/bin/env bash
# One-time environment setup on Discovery (run on a login node or interactive job):
#   bash scripts/setup_env.sh
set -euo pipefail
ROOT="${ROOT:-/dartfs/rc/nosnapshots/V/VaickusL-nb/EDIT_Interns_2026/users/Matthew_Flowerhill}"
ENV="${CYTOCLUSTER_ENV:-$ROOT/envs/cytocluster}"
source "$ROOT/anaconda3/etc/profile.d/conda.sh"
if [[ ! -d "$ENV" ]]; then
  conda env create -p "$ENV" -f "$(dirname "$0")/../envs/environment.yml"
fi
conda activate "$ENV"
pip install -e "$(dirname "$0")/..[all,dev]"
# optional: CONCH (gated; needs `huggingface-cli login` with an account that accepted the licence)
pip install "git+https://github.com/Mahmoodlab/CONCH.git" || echo "CONCH install failed (optional)"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
# torch and faiss each bundle an OpenMP runtime; make sure they coexist (set CYTOCLUSTER_FAISS=0 to fall back to sklearn)
python -c "import torch, faiss, numpy as np; x=np.random.rand(1000,16).astype('float32'); i=faiss.IndexFlatIP(16); i.add(x); i.search(x,5); print('faiss ok', faiss.__version__)" \
  || echo "WARNING: faiss failed alongside torch; export CYTOCLUSTER_FAISS=0"
cytocluster info
