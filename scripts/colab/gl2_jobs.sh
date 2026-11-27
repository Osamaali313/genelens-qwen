#!/usr/bin/env bash
# Workstream D Colab driver (session gl2). Run from WSL Ubuntu-24.04 (LF line endings!).
# Lessons learned the hard way (2026-11-26):
#  * `colab upload` of one big file fails through the Colab proxy: split into 20 MB parts, upload 4 in parallel, and
#    create the target directory first (the contents API cannot create parent directories).
#  * the bundle must NOT contain other workstreams' dirs (ml/multitask is ~400 MB): --exclude them.
#  * L4 may be refused while another session (gl3) runs; an A100 (about 8.2 CU/h vs 2.3 for L4) can still be granted.
#  * `colab exec` has a 30 s silence limit: start long jobs with Popen in the background and poll logs.
#
#   gl2_jobs.sh bundle   # build /tmp/gl2_bundle.tgz and 20 MB parts /tmp/gl2part_*   (slow: reads from /mnt/c)
#   gl2_jobs.sh up       # allocate (L4, else A100), upload parts + overrides, bootstrap, start the job chain
#   gl2_jobs.sh status   # chain/log tails + usage
#   gl2_jobs.sh pull     # download results (adapter, run manifest, logs, predictions, z files) into the repo
#   gl2_jobs.sh down     # colab stop -s gl2 + colab usage (ALWAYS run when finished or on error)
set -uo pipefail
export PATH="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin"
S=gl2
K="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
R=experiments/finetuning/run1_seed3407
A=/content/genelens/$R/adapter

vmpy() { local f; f=$(mktemp /tmp/gl2_XXXX.py); cat > "$f"; timeout "${TMO:-60}" colab exec -s $S -f "$f" </dev/null 2>&1 | tail -"${TAILN:-12}"; }
up1() { for t in 1 2 3 4; do timeout 300 colab upload -s $S "$1" "$2" </dev/null 2>&1 | tail -1 | grep -q Uploaded && return 0; sleep 5; done; echo "UPLOAD_FAIL $1"; return 1; }
export -f up1; export S

case "${1:-}" in
  bundle)
    rm -f /tmp/gl2_bundle.tgz /tmp/gl2part_*
    tar czf /tmp/gl2_bundle.tgz -C "$K" --exclude=ml/multitask --exclude=__pycache__ ml scripts/colab data/clean \
      benchmarks/adapt_eval benchmarks/predictions/hf/tuned_test_predictions.csv $R/adapter $R/dev_predictions_tuned.csv
    (cd /tmp && split -b 20M -d gl2_bundle.tgz gl2part_)
    ls /tmp/gl2part_* | wc -l
    ;;
  up)
    colab usage </dev/null 2>&1 | tail -3
    HW=L4
    if ! timeout 200 colab new -s $S --gpu L4 </dev/null 2>&1 | tail -1 | grep -q READY; then
      HW=A100; timeout 200 colab new -s $S --gpu A100 </dev/null 2>&1 | tail -1 | grep -q READY || { echo ALLOC_FAILED; exit 1; }
    fi
    echo "ALLOCATED $HW $(date +%H:%M:%S)"
    vmpy <<'PY'
import os
os.makedirs("/content/parts", exist_ok=True); os.makedirs("/content/override", exist_ok=True); print("dirs ok")
PY
    export -f up1; ls /tmp/gl2part_* | xargs -P 4 -I{} bash -c 'up1 {} /content/parts/$(basename {})'
    up1 "$K/scripts/colab/bootstrap_vm.py" /content/bootstrap_vm.py
    up1 "$K/ml/evaluation/incontext_eval.py" /content/override/incontext_eval.py
    up1 "$K/benchmarks/adapt_eval/incontext/design.json" /content/override/design.json
    up1 "$K/benchmarks/adapt_eval/incontext/neighbours.npz" /content/override/neighbours.npz
    vmpy <<'PY'
import subprocess
r = subprocess.run("cd /content && cat parts/gl2part_* > genelens_bundle.tgz && ls -l genelens_bundle.tgz", shell=True, capture_output=True, text=True, timeout=25)
print(r.stdout.strip(), r.stderr[-200:])
subprocess.Popen("cd /content && nohup python /content/bootstrap_vm.py > /content/bootstrap.log 2>&1 &", shell=True)
print("bootstrap started")
PY
    for i in $(seq 1 90); do
      out=$(TAILN=4 vmpy <<'PY'
import subprocess
print(subprocess.run("tail -n 3 /content/bootstrap.log | cut -c1-160", shell=True, capture_output=True, text=True, timeout=15).stdout)
PY
)
      echo "$out" | grep -q "BOOTSTRAP OK" && { echo BOOT_OK; break; }
      echo "$out" | grep -qE "FAILED|Traceback" && { echo BOOT_FAILED; echo "$out"; exit 2; }
      sleep 20
    done
    # job chain: v2 smoke -> v2 training (only if smoke passed) -> Job 1 (adapt_eval z-scores) -> Job 1b (minimal in-context)
    vmpy <<PY
import subprocess
chain = '''cd /content
cp /content/override/incontext_eval.py /content/genelens/ml/evaluation/
cp /content/override/design.json /content/override/neighbours.npz /content/genelens/benchmarks/adapt_eval/incontext/
cd /content/genelens
python ml/training/train_sft.py --out /content/smoke_v2 --smoke --seq_format spaced --skip_base_eval > /content/smoke_v2.log 2>&1; SRC=\$?; echo SMOKE_V2_DONE rc=\$SRC
if [ \$SRC = 0 ]; then
  timeout 10800 python ml/training/train_sft.py --out /content/run_v2 --seq_format spaced --seed 3407 --epochs 2 --lr 2e-4 --rank 32 --alpha 32 --batch 32 --skip_base_eval > /content/train_v2.log 2>&1; echo TRAIN_V2_DONE rc=\$?
else echo TRAIN_V2_SKIPPED_SMOKE_FAILED; fi
python benchmarks/adapt_eval/score_adapt_eval.py score --adapter $A > /content/job1.log 2>&1; echo JOB1_DONE rc=\$?
python ml/evaluation/incontext_eval.py score --kind tuned --adapter $A > /content/job1b_tuned.log 2>&1; echo JOB1B_TUNED_DONE rc=\$?
echo CHAIN_FINISHED
'''
open("/content/chain.sh", "w").write(chain)
subprocess.Popen("nohup bash /content/chain.sh > /content/chain.log 2>&1 &", shell=True)
print("chain started")
PY
    ;;
  status)
    TAILN=25 vmpy <<'PY'
import subprocess
def run(c): return subprocess.run(c, shell=True, capture_output=True, text=True, timeout=20).stdout
print(run("cat /content/chain.log; for f in smoke_v2 train_v2 job1 job1b_tuned; do [ -f /content/$f.log ] && (echo \"[$f]\"; tail -c 300 /content/$f.log | tr '\\r' '\\n' | tail -2 | cut -c1-200); done"))
PY
    colab usage </dev/null 2>&1 | tail -3
    ;;
  pull)
    vmpy <<'PY'
import subprocess
cmd = ("cd /content && for f in smoke_v2 train_v2 job1 job1b_tuned chain; do cp $f.log run_v2/ 2>/dev/null; done; "
       "mkdir -p pull && cd run_v2 && tar czf /content/pull_v2.tgz --exclude=merged_16bit --exclude=checkpoints . && "
       "cd /content/genelens && tar czf /content/pull_aux.tgz benchmarks/adapt_eval/_raw/zscored_*.csv benchmarks/adapt_eval/_raw/score_report.json "
       "benchmarks/adapt_eval/incontext/tuned__*.csv; ls -la /content/pull_*.tgz")
r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=28); print(r.stdout, r.stderr[-300:])
PY
    mkdir -p "$K/experiments/finetuning/run_v2_spaced"
    for f in pull_v2 pull_aux; do for t in 1 2 3; do timeout 300 colab download -s $S /content/$f.tgz /tmp/gl2_$f.tgz </dev/null && break; sleep 10; done; done
    tar xzf /tmp/gl2_pull_v2.tgz -C "$K/experiments/finetuning/run_v2_spaced" && tar xzf /tmp/gl2_pull_aux.tgz -C "$K"
    ;;
  down)
    colab stop -s $S </dev/null; colab usage </dev/null 2>&1 | tail -4
    ;;
  *) sed -n '14,19p' "${BASH_SOURCE[0]}"; exit 1 ;;
esac
