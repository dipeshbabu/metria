#!/bin/bash
# STAGED: native GPU qualification of remote endpoint verification with host
# evidence collectors (#238), on ONE GPU.
#
# Two `vllm serve` processes share the GPU (half the memory each). Beside each
# runs `metria collector serve`, which reads the server process's command line,
# model files and GPU facts and signs them (HMAC test keys generated here).
#
# Cases (each a full `metria recipe prepare-endpoint` + `metria verify`):
#   observed       auto vs fp8 KV, declared, collectors   -> policy decides; collector_observed
#   contradiction  candidate declared fp8 but serves auto  -> INSUFFICIENT_EVIDENCE
#   forged_keys    verifier trusts a different key          -> INSUFFICIENT_EVIDENCE
#   undeclared     candidate max_model_len differs, undeclared -> NOT_COMPARABLE
#   claim_only     auto vs fp8 declared, no collectors      -> policy decides; claimed
#
# Environment: WORK (directory from setup_vllm_cuda.sh: venv/, metria-src/,
# model_root), OUT (new evidence directory). CUDA forward compatibility is
# used when /usr/local/cuda-12.9/compat exists (older host drivers).
set -u
WORK=${WORK:?}; OUT=${OUT:?}
cd "$WORK"; model=$(cat model_root)
[ -d /usr/local/cuda-12.9/compat ] && export LD_LIBRARY_PATH=/usr/local/cuda-12.9/compat
# FlashInfer JIT-compiles kernels on first use and needs nvcc 12.8+.
[ -x /usr/local/cuda-12.9/bin/nvcc ] && export CUDA_HOME=/usr/local/cuda-12.9 \
  PATH=/usr/local/cuda-12.9/bin:$PATH
export PYTHONPATH="$WORK/metria-src/src" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 \
  HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1
mkdir -p "$OUT"
tok="$WORK/tokenizer"; mkdir -p "$tok"
cp "$model"/tokenizer.json "$model"/tokenizer_config.json "$model"/special_tokens_map.json \
  "$model"/vocab.json "$model"/merges.txt "$tok"/ 2>/dev/null
py=venv/bin/python

serve() {  # port kv max_len log
  venv/bin/vllm serve "$model" --served-model-name smollm2 --dtype float16 \
    --max-model-len "$3" --enforce-eager --max-num-seqs 1 --gpu-memory-utilization 0.4 \
    --kv-cache-dtype "$2" --host 127.0.0.1 --port "$1" > "$4" 2>&1 &
  echo $!
}
wait_ready() {
  for _ in $(seq 1 240); do curl -sf "http://127.0.0.1:$1/v1/models" >/dev/null && return 0; sleep 2; done
  return 1
}
collector() {  # server_pid port key_env_value key_id log
  METRIA_COLLECTOR_KEY="$3" $py -m metria collector serve --pid "$1" --key-id "$4" \
    --port "$2" > "$5" 2>&1 &
  echo $!
}

$py - "$OUT" <<'PY'
import json, sys
out = sys.argv[1]
rows = [("story", "Once upon a time"), ("dog", "The little dog"),
        ("capital", "The capital of France is"), ("arithmetic", "Two plus two equals")]
with open(f"{out}/workload.jsonl", "w") as f:
    for pid, prompt in rows:
        f.write(json.dumps({"id": pid, "prompt": prompt,
                            "checks": [{"id": "answered", "kind": "nonempty"}]}) + "\n")
json.dump({"schema": "metria.verification_policy.v1", "criteria": [
    {"target": "quality.candidate_pass_rate", "version": "1", "min": 1.0},
    {"target": "behavior.trajectory_kld_mean", "version": "0.1.0", "max": 0.5},
]}, open(f"{out}/policy.json", "w"), indent=2)
PY

key=$($py -m metria collector keygen)
other=$($py -m metria collector keygen)
ring() { printf '{"qual-l4": {"algorithm": "hmac-sha256", "key": "%s"}}' "$1"; }
export METRIA_REFERENCE_URL=http://127.0.0.1:8911 METRIA_CANDIDATE_URL=http://127.0.0.1:8912 \
  METRIA_REFERENCE_COLLECTOR=http://127.0.0.1:9111 METRIA_CANDIDATE_COLLECTOR=http://127.0.0.1:9112

run_case() {  # name cand_kv cand_max_len declared_cand_kv collectors(yes|no) ring_key
  name=$1
  ref=$(serve 8911 auto 512 "$OUT/serve-$name-reference.log")
  wait_ready 8911 || { echo "$name: reference did not start"; kill "$ref"; return; }
  cand=$(serve 8912 "$2" "$3" "$OUT/serve-$name-candidate.log")
  wait_ready 8912 || { echo "$name: candidate did not start"; kill "$ref" "$cand"; return; }
  extra=()
  pids=()
  if [ "$5" = yes ]; then
    pids+=("$(collector "$ref" 9111 "$key" qual-l4 "$OUT/collector-$name-reference.log")")
    pids+=("$(collector "$cand" 9112 "$key" qual-l4 "$OUT/collector-$name-candidate.log")")
    sleep 3
    export METRIA_COLLECTOR_KEYS="$(ring "$6")"
    extra=(--reference-collector-url-env METRIA_REFERENCE_COLLECTOR
           --candidate-collector-url-env METRIA_CANDIDATE_COLLECTOR
           --collector-keys-env METRIA_COLLECTOR_KEYS
           --reference-deployment auto-pool --candidate-deployment candidate-pool
           --required-fact engine.kv_cache_dtype)
  fi
  $py -m metria recipe prepare-endpoint --model-id smollm2 --tokenizer "$tok" \
    --workload "$OUT/workload.jsonl" --policy "$OUT/policy.json" \
    --reference-url-env METRIA_REFERENCE_URL --candidate-url-env METRIA_CANDIDATE_URL \
    --reference-declared kv_cache_dtype=auto --candidate-declared "kv_cache_dtype=$4" \
    --max-tokens 16 --measured-trials 2 --staged-kld --timeout 300 "${extra[@]}" \
    --output "$OUT/$name.study.json" > "$OUT/$name.log" 2>&1
  $py -m metria verify "$OUT/$name.study.json" --output "$OUT/$name" >> "$OUT/$name.log" 2>&1
  echo "$name exit=$?"
  kill "${pids[@]}" "$ref" "$cand" 2>/dev/null; wait 2>/dev/null
  sleep 5
}

run_case observed fp8 512 fp8 yes "$key"
run_case contradiction auto 512 fp8 yes "$key"
run_case forged_keys fp8 512 fp8 yes "$other"
run_case undeclared auto 1024 auto yes "$key"
run_case claim_only fp8 512 fp8 no ""
nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total --format=csv > "$OUT/gpu.txt"
echo COLLECTOR_QUAL_DONE
