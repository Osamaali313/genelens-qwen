#!/usr/bin/env bash
# Run from WSL/Linux/macOS (the Colab CLI does not support native Windows).
#   scripts/colab/run_on_colab.sh up   [A100|L4|T4|H100]   # provision + upload + install
#   scripts/colab/run_on_colab.sh train "<train_sft.py args>"   # background training
#   scripts/colab/run_on_colab.sh log                      # tail the training log
#   scripts/colab/run_on_colab.sh pull <remote_dir> <local_dir>   # download small outputs
#   scripts/colab/run_on_colab.sh down                     # release the VM (stops billing)
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
SESSION="${GL_SESSION:-gl}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cmd="${1:-}"; shift || true

case "$cmd" in
  up)
    GPU="${1:-A100}"
    tar czf /tmp/genelens_bundle.tgz -C "$ROOT" ml scripts/colab data/clean
    colab new -s "$SESSION" --gpu "$GPU" --high-mem
    colab upload -s "$SESSION" /tmp/genelens_bundle.tgz /content/genelens_bundle.tgz
    colab exec -s "$SESSION" -f "$ROOT/scripts/colab/bootstrap_vm.py"
    colab status -s "$SESSION"
    ;;
  train)
    ARGS="$*"
    colab exec -s "$SESSION" <<PY
import subprocess
subprocess.Popen("cd /content/genelens && nohup python ml/training/train_sft.py $ARGS > /content/train.log 2>&1 &", shell=True)
print("training started in background")
PY
    ;;
  log)
    colab exec -s "$SESSION" <<'PY'
import subprocess
print(subprocess.run("tail -n 40 /content/train.log; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv", shell=True, capture_output=True, text=True).stdout)
PY
    ;;
  pull)
    REMOTE="$1"; LOCAL="$2"; mkdir -p "$LOCAL"
    colab exec -s "$SESSION" <<PY
import subprocess
print(subprocess.run("cd $REMOTE && tar czf /content/pull.tgz --exclude=merged_16bit --exclude=checkpoints . && ls -la /content/pull.tgz", shell=True, capture_output=True, text=True).stdout)
PY
    colab download -s "$SESSION" /content/pull.tgz "$LOCAL/pull.tgz"
    tar xzf "$LOCAL/pull.tgz" -C "$LOCAL"
    ;;
  down)
    colab stop -s "$SESSION"
    colab usage
    ;;
  *) sed -n '2,8p' "${BASH_SOURCE[0]}"; exit 1 ;;
esac
