#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/London:$PWD/Chain:$PWD"
unset PYTHONOPTIMIZE
get_repo() {
  if [ ! -d "$1" ]; then
    git clone --no-checkout "$2" "$1"
    git -C "$1" checkout --detach "$3"
  fi
  if [ "$(git -C "$1" rev-parse HEAD)" != "$3" ]; then
    echo "Existing $1 checkout is at a different revision. Use a fresh extracted folder." >&2
    exit 1
  fi
}
if [ "$#" -eq 0 ]; then
  echo 'Usage: bash run.sh setup | test | pilot | london | all | solver | full | plan'
  exit 0
fi
if [ "$1" = setup ]; then
  command -v git >/dev/null || { echo 'Git is required.'; exit 1; }
  command -v python3.12 >/dev/null || { echo 'Install Python 3.12 and retry.'; exit 1; }
  if [ ! -x .venv/bin/python ]; then python3.12 -m venv .venv; fi
  .venv/bin/python -m pip install -r requirements.txt
  get_repo London https://github.com/kirtisoglu/London-Ambulance-Service-System.git 15e76ea2781cc32f20016d91d9d14b055e88c829
  get_repo Chain https://github.com/kirtisoglu/FalcomChain.git af811ee8bb1a691bb666f312201c54b3887e776c
  .venv/bin/python -c 'import run_strict; import pyarrow.parquet as pq; pq.read_schema(run_strict.las.REAL_TRAVEL); print("Ready. Run bash run.sh test")'
  exit 0
fi
if [ ! -x .venv/bin/python ]; then echo 'Run bash run.sh setup first.'; exit 1; fi
exec .venv/bin/python launch.py "$@"
