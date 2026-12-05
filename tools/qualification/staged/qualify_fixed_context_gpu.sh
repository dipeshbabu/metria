#!/bin/bash
# STAGED: native fixed-context top-k KL qualification (#248) on ONE GPU.
#
# Reference: SmolLM2-360M-Instruct, float16, auto KV cache. Candidates, served
# one at a time beside it:
#   aa          identical configuration             -> expected KL 0
#   fp8_kv      FP8 KV cache                        -> small KL
#   bf16        bfloat16 weights and activations    -> larger KL
#   other_model SmolLM2-135M base (same vocabulary) -> large KL (negative)
# Each runs fixed_context_kld.py over the load-qualification chat workload.
#
# Environment: WORK (from setup_vllm_cuda.sh, with both pinned SmolLM2 models
# downloaded), OUT (new directory), LOAD (a qualify_endpoint_load_gpu.sh OUT).
set -u
WORK=${WORK:?}; OUT=${OUT:?}; LOAD=${LOAD:?}
here=$(cd "$(dirname "$0")" && pwd)
cd "$WORK"
[ -d /usr/local/cuda-12.9/compat ] && export LD_LIBRARY_PATH=/usr/local/cuda-12.9/compat
[ -x /usr/local/cuda-12.9/bin/nvcc ] && export CUDA_HOME=/usr/local/cuda-12.9 \
  PATH=/usr/local/cuda-12.9/bin:$PATH
export PYTHONPATH="$WORK/metria-src/src" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 \
  HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1
mkdir -p "$OUT"
py=venv/bin/python
tok="$WORK/tokenizer-360m"
snapshot() {  # manifest
  $py - "$WORK" "$1" <<'PY'
import json, sys
from huggingface_hub import snapshot_download
d = json.load(open(f"{sys.argv[1]}/metria-src/{sys.argv[2]}"))
print(snapshot_download(d["model_id"], revision=d["revision"],
                        allow_patterns=sorted(d["files"]), cache_dir=f"{sys.argv[1]}/hf"))
PY
}
instruct=$(snapshot examples/pilot/model-manifest.json)
base=$(snapshot tools/qualification/vllm-smollm2-135m.json)
cp "$LOAD/workload.jsonl" "$OUT/workload.jsonl"

serve() {  # port model dtype kv log
  # A leftover server on the port would answer in place of the new one.
  if curl -sf "http://127.0.0.1:$1/v1/models" >/dev/null; then
    echo "port $1 is already serving; stop it first" >&2; return 1
  fi
  venv/bin/vllm serve "$2" --served-model-name smollm2 --dtype "$3" --kv-cache-dtype "$4" \
    --max-model-len 2048 --enforce-eager --max-num-seqs 4 --no-enable-prefix-caching \
    --gpu-memory-utilization 0.4 --host 127.0.0.1 --port "$1" > "$5" 2>&1 &
  echo $!
}
wait_ready() {
  for _ in $(seq 1 240); do curl -sf "http://127.0.0.1:$1/v1/models" >/dev/null && return 0; sleep 2; done
  return 1
}

ref=$(serve 8941 "$instruct" float16 auto "$OUT/serve-reference.log") || exit 1
wait_ready 8941 || { echo "reference did not start"; exit 1; }
run_case() {  # name model dtype kv
  cand=$(serve 8942 "$2" "$3" "$4" "$OUT/serve-$1.log") || { echo "$1: port busy"; return; }
  if wait_ready 8942; then
    $py "$here/fixed_context_kld.py" \
      --reference-url http://127.0.0.1:8941 --candidate-url http://127.0.0.1:8942 \
      --model smollm2 --tokenizer "$tok" --workload "$OUT/workload.jsonl" \
      --max-tokens 32 --top-k 20 --k-values 1,5,10,20 \
      --output "$OUT/$1.json" > "$OUT/$1.log" 2>&1
    echo "$1 exit=$?"
  else
    echo "$1: candidate did not start"
  fi
  kill "$cand" 2>/dev/null; wait "$cand" 2>/dev/null; sleep 5
}
run_case aa "$instruct" float16 auto
run_case fp8_kv "$instruct" float16 fp8
run_case bf16 "$instruct" bfloat16 auto
run_case other_model "$base" float16 auto
kill "$ref" 2>/dev/null; wait 2>/dev/null
nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total --format=csv > "$OUT/gpu.txt"
echo FIXED_CONTEXT_DONE
