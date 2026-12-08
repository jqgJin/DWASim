#!/usr/bin/env bash
set -euo pipefail
# Usage: bash run_mag.sh /data/mag /scratch/dwasim/mag_main [cuda|cpu]
root=${1:?Expected the ogbn-mag directory containing raw/ and split/}
work=${2:?Expected a new output directory}
device=${3:-cuda}
scriptdir=$(cd -- "$(dirname -- "$0")" && pwd)
test -f "$root/raw/num-node-dict.csv.gz" || { echo "Cannot find MAG raw data under $root" >&2; exit 2; }
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
python -c 'import sys,torch; sys.exit("CUDA unavailable; specify cpu or install the correct PyTorch build") if sys.argv[1]=="cuda" and not torch.cuda.is_available() else None' "$device"
if [[ $# -eq 4 ]]; then
  python "$scriptdir/run.py" prepare --dataset mag --root "$root" --work "$work" --per-class 24 --extend-from "$4" --val-n 2048 --test-n all --block 64
elif [[ $# -le 3 ]]; then
  python "$scriptdir/run.py" prepare --dataset mag --root "$root" --work "$work" --per-class 12 --val-n 2048 --test-n all --block 64
else
  echo "Usage: bash run_mag.sh DATA NEW_WORK [cuda|cpu] [PARENT_12_RUN]" >&2
  exit 2
fi
python -m pip freeze > "$work/environment.txt"
for seed in 4732924 4732925 4732926; do
  python "$scriptdir/run.py" fit --work "$work" --device "$device" --threads 4 --epochs 40 --fit-seed "$seed"
done
for seed in 4732924 4732925 4732926; do
  python "$scriptdir/run.py" evaluate --work "$work" --threads 4 --fit-seed "$seed"
done
