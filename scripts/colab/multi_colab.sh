#!/usr/bin/env bash
# GeneLens-Multi Colab driver (session gl3). Run from WSL (Colab CLI is not available on native Windows).
#   multi_colab.sh auth                     # NON-interactive auth probe: prints AUTH_OK / AUTH_EXPIRED (never answers prompts)
#   multi_colab.sh up [L4|A100] <tier>      # new VM, upload code + mixture (train/dev only; NO test), bootstrap pinned stack
#   multi_colab.sh smoke                    # 30-step pipeline check on the VM
#   multi_colab.sh train [extra args]       # background training (resumes automatically if a checkpoint exists)
#   multi_colab.sh log                      # tail the log + GPU state
#   multi_colab.sh pull-ckpt                # latest adapter checkpoint -> experiments/finetuning/multi_run1/checkpoints_pulled/
#   multi_colab.sh eval-dev                 # background: score full dev of every task with the final adapter
#   multi_colab.sh pull-eval <dev|test>     # download predictions/metrics of that split
#   multi_colab.sh up-test                  # upload the frozen test files (ONLY after dev results are recorded; R3)
#   multi_colab.sh eval-test                # background: score test once per task (--final)
#   multi_colab.sh export                   # build llama.cpp, convert merged model, quantize (background)
#   multi_colab.sh parity                   # llama-server parity vs HF on a stratified dev sample
#   multi_colab.sh pull-final               # adapter, run_manifest.json, train.log, GGUF -> multi_run1/ and models/gguf_multi/
#   multi_colab.sh down                     # stop the VM and show usage
# Every remote step runs as a background process (nohup) and is polled: `colab exec` drops after 30 s of silence.
set -uo pipefail
export PATH="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin"
S="${GL_SESSION:-gl3}"
K="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MT="$K/ml/multitask"
EXP="$K/experiments/finetuning/multi_run1"
cmd="${1:-}"; shift || true

# run python code on the VM, retrying (exec drops under VM load)
px() {  # px "<python code>" [timeout]
  local f; f="$(mktemp /tmp/gl3_px.XXXXXX.py)"; printf '%s\n' "$1" > "$f"
  local n=0
  while [ $n -lt 5 ]; do
    if timeout "${2:-240}" colab exec -s "$S" --timeout 200 -f "$f" </dev/null; then rm -f "$f"; return 0; fi
    n=$((n+1)); sleep 10
  done
  rm -f "$f"; return 1
}
bg() {  # bg "<shell command>" : write it to a script on the VM and start it detached
  local f; f="$(mktemp /tmp/gl3_bg.XXXXXX.sh)"; printf '%s\n' "$1" > "$f"
  local id; id="$(date +%s)"   # unique name per job: never overwrite a script that is still running
  colab upload -s "$S" "$f" "/content/bg_job_$id.sh" </dev/null
  px "import subprocess; subprocess.Popen('nohup bash /content/bg_job_$id.sh > /content/bg_job_$id.log 2>&1 &', shell=True); print('started bg_job_$id')"
  rm -f "$f"
}

case "$cmd" in
  auth)
    out="$(timeout 60 colab usage </dev/null 2>&1)"
    if echo "$out" | grep -qi "Current balance"; then echo AUTH_OK; echo "$out" | tail -8
    else echo AUTH_EXPIRED; fi ;;
  up)
    GPU="${1:-L4}"; TIER="${2:-full}"
    MIX="$MT/data/mix_$TIER"
    [ -f "$MIX/train.csv" ] || { echo "build the mixture first: python ml/multitask/build_mixture.py --tier $TIER --out $MIX"; exit 1; }
    tar czf /tmp/gl3_bundle.tgz -C "$K" ml/multitask/*.py ml/multitask/tasks.json ml/multitask/mixture_config.json
    tar czf /tmp/gl3_mix.tgz -C "$MIX" train.csv dev_monitor.csv dev mixture_manifest.json
    colab new -s "$S" --gpu "$GPU" </dev/null || exit 1
    colab upload -s "$S" /tmp/gl3_bundle.tgz /content/genelens_bundle.tgz </dev/null
    colab upload -s "$S" /tmp/gl3_mix.tgz /content/mix.tgz </dev/null
    colab upload -s "$S" "$K/scripts/colab/bootstrap_vm.py" /content/bootstrap_vm.py </dev/null
    bg "mkdir -p /content/mix && tar xzf /content/mix.tgz -C /content/mix && cd /content && python bootstrap_vm.py > /content/bootstrap.log 2>&1"
    echo "bootstrap running in background; poll with: $0 log" ;;
  smoke)
    bg "cd /content/genelens && python ml/multitask/train_multitask.py --data /content/mix --out /content/smoke --smoke --no_merge > /content/smoke.log 2>&1" ;;
  train)
    bg "cd /content/genelens && python ml/multitask/train_multitask.py --data /content/mix --out /content/multi_run1 --resume $* >> /content/train.log 2>&1" ;;
  log)
    px "import subprocess
def run(c): return subprocess.run(c, shell=True, capture_output=True, text=True, timeout=25).stdout
print(run('tail -c 900 /content/train.log | tr \"\\r\" \"\\n\" | tail -6'))
print('--- bootstrap'); print(run('tail -n 3 /content/bootstrap.log 2>/dev/null'))
print(run('nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader; ls /content/multi_run1/checkpoints 2>/dev/null'))" 60 ;;
  resume-up)   # after a VM death: `up` first, then this, then `train` (the trainer resumes from the newest checkpoint)
    T="${1:?path to ckpt_<step>.tgz pulled earlier}"; STEP="$(basename "$T" .tgz | sed 's/ckpt_//')"
    colab upload -s "$S" "$T" "/content/ckpt_resume.tgz" </dev/null
    px "import subprocess; print(subprocess.run('mkdir -p /content/multi_run1/checkpoints/checkpoint-$STEP && tar xzf /content/ckpt_resume.tgz -C /content/multi_run1/checkpoints/checkpoint-$STEP && ls -la /content/multi_run1/checkpoints/checkpoint-$STEP', shell=True, capture_output=True, text=True, timeout=170).stdout)" 240 ;;
  state)   # loss/grad-norm/eval-loss history from the latest checkpoint's trainer_state.json (stdout of the log is block-buffered)
    px "import json,glob
c=sorted(glob.glob('/content/multi_run1/checkpoints/checkpoint-*'), key=lambda p:int(p.rsplit('-',1)[1]))
print('latest', c[-1] if c else None)
d=json.load(open(c[-1]+'/trainer_state.json')) if c else {'log_history':[]}
h=d['log_history']
print('train (step,loss,gradnorm):', [(x['step'], round(float(x['loss']),3), round(float(x['grad_norm']),2)) for x in h if 'loss' in x])
print('eval (step,loss):', [(x['step'], round(float(x['eval_loss']),4)) for x in h if 'eval_loss' in x])" 90 ;;
  losses)   # last N logged (loss, grad_norm) pairs + eval losses + current step
    N="${1:-25}"
    px "import re
s=open('/content/train.log',errors='ignore').read().replace('\\r','\\n')
ls=re.findall(r\"'loss': '?([0-9.]+)'?, 'grad_norm': '?([0-9.]+)\", s)
ev=re.findall(r\"'eval_loss': '?([0-9.]+)\", s)
st=re.findall(r'(\\d+)/(\\d+) \\[', s)
print('step', st[-1] if st else None, '| n_logged', len(ls))
print('loss/gradnorm (every 20 steps):', [(l, round(float(g),2)) for l,g in ls[-$N:]])
print('eval_loss:', ev)" 90 ;;
  tail)
    F="${1:?remote file}"; N="${2:-12}"
    px "import subprocess; print(subprocess.run(r'''tail -c 3000 $F | tr \"\\r\" \"\\n\" | tail -n $N''', shell=True, capture_output=True, text=True, timeout=20).stdout)" 60 ;;
  pull-ckpt)
    mkdir -p "$EXP/checkpoints_pulled"
    px "import subprocess,glob
cks=sorted(glob.glob('/content/multi_run1/checkpoints/checkpoint-*'), key=lambda p:int(p.rsplit('-',1)[1]))
assert cks, 'no checkpoint yet'
c=cks[-1]; step=c.rsplit('-',1)[1]
r=subprocess.run(f'cd {c} && tar czf /content/ckpt_{step}.tgz adapter_model.safetensors adapter_config.json trainer_state.json optimizer.pt scheduler.pt rng_state.pth training_args.bin && ls -la /content/ckpt_{step}.tgz', shell=True, capture_output=True, text=True, timeout=170)
print('STEP', step, r.stdout, r.stderr[-200:])" 240 | tee /tmp/gl3_ck.txt
    step="$(sed -n 's/^STEP \([0-9]*\).*/\1/p' /tmp/gl3_ck.txt | tail -1)"
    [ -n "$step" ] && timeout 600 colab download -s "$S" "/content/ckpt_$step.tgz" "$EXP/checkpoints_pulled/ckpt_$step.tgz" </dev/null && ls -la "$EXP/checkpoints_pulled" ;;
  eval-dev)
    bg "cd /content/genelens && python ml/multitask/eval_multitask.py --adapter /content/multi_run1/adapter --split dev --data /content/mix --out /content/eval_dev > /content/eval_dev.log 2>&1" ;;
  up-test)
    tar czf /tmp/gl3_test.tgz -C "$MT/data/prepared_test" .
    colab upload -s "$S" /tmp/gl3_test.tgz /content/test.tgz </dev/null
    px "import subprocess; print(subprocess.run('mkdir -p /content/testdata && tar xzf /content/test.tgz -C /content/testdata && ls /content/testdata | wc -l', shell=True, capture_output=True, text=True).stdout)" ;;
  eval-test)
    bg "cd /content/genelens && python ml/multitask/eval_multitask.py --adapter /content/multi_run1/adapter --split test --final --data /content/testdata --out /content/eval_test > /content/eval_test.log 2>&1" ;;
  pull-eval)
    SP="${1:?dev|test}"; mkdir -p "$K/benchmarks/reports/multi/raw_$SP"
    px "import subprocess; r=subprocess.run('cd /content/eval_$SP && tar czf /content/eval_$SP.tgz . && ls -la /content/eval_$SP.tgz', shell=True, capture_output=True, text=True, timeout=170); print(r.stdout)" 60
    timeout 600 colab download -s "$S" "/content/eval_$SP.tgz" "/tmp/gl3_eval_$SP.tgz" </dev/null
    tar xzf "/tmp/gl3_eval_$SP.tgz" -C "$K/benchmarks/reports/multi/raw_$SP" && ls "$K/benchmarks/reports/multi/raw_$SP" | head ;;
  build-llama)   # can run during training (nice -n 19 inside build_llamacpp.py)
    colab upload -s "$S" "$K/scripts/colab/build_llamacpp.py" /content/build_llamacpp.py </dev/null
    bg "cd /content && python build_llamacpp.py > build.log 2>&1" ;;
  export)
    colab upload -s "$S" "$K/scripts/colab/convert_quantize.py" /content/convert_quantize.py </dev/null
    bg "cd /content && python convert_quantize.py /content/multi_run1/merged_16bit /content/gguf > convert.log 2>&1" ;;
  parity)
    colab upload -s "$S" "$MT/parity_gguf.py" /content/genelens/ml/multitask/parity_gguf.py </dev/null
    bg "cd /content/genelens && python ml/multitask/parity_gguf.py --gguf /content/gguf/genelens-qwen3-4b-promoter-Q5_K_M.gguf --server /content/llama.cpp/build/bin/llama-server --hf_preds /content/eval_dev --data /content/mix --out /content/parity --n_per_task 300 > /content/parity.log 2>&1" ;;
  pull-final)
    mkdir -p "$EXP" "$K/models/gguf_multi"
    px "import subprocess; r=subprocess.run('cd /content/multi_run1 && cp /content/train.log ./train.log && tar czf /content/pull_final.tgz --exclude=merged_16bit --exclude=checkpoints . && ls -la /content/pull_final.tgz', shell=True, capture_output=True, text=True, timeout=170); print(r.stdout)" 60
    timeout 900 colab download -s "$S" /content/pull_final.tgz /tmp/gl3_pull_final.tgz </dev/null
    tar xzf /tmp/gl3_pull_final.tgz -C "$EXP"
    for q in Q5_K_M Q4_K_M; do
      timeout 1800 colab download -s "$S" "/content/gguf/genelens-qwen3-4b-promoter-$q.gguf" "$K/models/gguf_multi/genelens-multi-qwen3-4b-$q.gguf" </dev/null || true
    done
    timeout 120 colab download -s "$S" /content/gguf/gguf_manifest.json "$K/models/gguf_multi/gguf_manifest_vm.json" </dev/null || true
    (cd "$K/models/gguf_multi" && sha256sum *.gguf > SHA256SUMS.txt && cat SHA256SUMS.txt) ;;
  down)
    colab stop -s "$S" </dev/null; colab usage </dev/null | tail -8 ;;
  *) sed -n '2,19p' "${BASH_SOURCE[0]}"; exit 1 ;;
esac
