#!/usr/bin/env bash
# Run inside the active Python 3.7.16 environment, before the full MAG run.
set -euo pipefail
device=${1:-cuda}
project=$(cd -- "$(dirname -- "$0")" && pwd)
python -c 'import sys,numpy,scipy,sklearn,torch; print("Python:",sys.version,"NumPy:",numpy.__version__,"SciPy:",scipy.__version__,"scikit-learn:",sklearn.__version__,"torch:",torch.__version__,"CUDA build:",torch.version.cuda)'
mkdir -p runs
work=$(mktemp -d runs/smoke37.XXXXXXXX)
python "$project/run.py" prepare --dataset toy --work "$work/toy"
python "$project/run.py" fit --work "$work/toy" --device "$device" --epochs 2
python "$project/run.py" evaluate --work "$work/toy"
echo "SMOKE PASSED: $work/toy/evaluation/metrics.json"
