#!/bin/bash
# STAGED: native case study for diagnosis and one-factor follow-up recipes
# (#249), on ONE GPU with SmolLM2-360M-Instruct.
#
# 1. combined: the candidate declares two changes at once (FP8 KV cache and
#    max_num_seqs 1) against an auto-KV, max_num_seqs 16 reference.
# 2. `metria diagnose --emit-follow-ups` turns the findings into one-factor
#    recipes. This script runs each `isolate_<key>` recipe against a candidate
#    deployed with only that factor changed, plus the A/A baseline.
# 3. `metria diagnose` summarizes every follow-up bundle.
#
# Environment: WORK (from setup_vllm_cuda.sh), OUT (new evidence directory),
# LOAD (a finished qualify_endpoint_load_gpu.sh OUT, for its workload, policy
# and pinned tokenizer directory).
set -u
WORK=${WORK:?}; OUT=${OUT:?}; LOAD=${LOAD:?}
cd "$WORK"
[ -d /usr/local/cuda-12.9/compat ] && export LD_LIBRARY_PATH=/usr/local/cuda-12.9/compat
[ -x /usr/local/cuda-12.9/bin/nvcc ] && export CUDA_HOME=/usr/local/cuda-12.9 \
  PATH=/usr/local/cuda-12.9/bin:$PATH
export PYTHONPATH="$WORK/metria-src/src" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 \
  HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1
mkdir -p "$OUT"
py=venv/bin/python
tok="$WORK/tokenizer-360m"
model=$($py - "$WORK" <<'PY'
import json, sys
from huggingface_hub import snapshot_download
d = json.load(open(f"{sys.argv[1]}/metria-src/examples/pilot/model-manifest.json"))
print(snapshot_download(d["model_id"], revision=d["revision"],
                        allow_patterns=sorted(d["files"]), cache_dir=f"{sys.argv[1]}/hf"))
PY
)
cp "$LOAD/workload.jsonl" "$OUT/workload.jsonl"
$py - "$LOAD/policy.json" "$OUT/policy.json" <<'PY'
import json, sys
policy = json.load(open(sys.argv[1]))
policy["criteria"].append(
    {"target": "behavior.trajectory_kld_mean", "version": "0.1.0", "max": 0.05})
json.dump(policy, open(sys.argv[2], "w"), indent=2)
PY

serve() {  # port kv max_num_seqs log
  venv/bin/vllm serve "$model" --served-model-name smollm2-instruct --dtype float16 \
    --max-model-len 2048 --enforce-eager --max-num-seqs "$3" --kv-cache-dtype "$2" \
    --gpu-memory-utilization 0.4 --host 127.0.0.1 --port "$1" > "$4" 2>&1 &
  echo $!
}
wait_ready() {
  for _ in $(seq 1 240); do curl -sf "http://127.0.0.1:$1/v1/models" >/dev/null && return 0; sleep 2; done
  return 1
}
export METRIA_REFERENCE_URL=http://127.0.0.1:8931 METRIA_CANDIDATE_URL=http://127.0.0.1:8932
verify() {  # study output_name
  $py -m metria verify "$1" --output "$OUT/$2" > "$OUT/$2.log" 2>&1
  echo "$2 exit=$?"
  $py -m metria diagnose "$OUT/$2" > "$OUT/$2.diagnosis.md" 2>>"$OUT/$2.log"
  $py -m metria diagnose "$OUT/$2" --json > "$OUT/$2.diagnosis.json" 2>>"$OUT/$2.log"
}
swap_candidate() {  # kv max_num_seqs name
  [ -n "${cand:-}" ] && { kill "$cand" 2>/dev/null; wait "$cand" 2>/dev/null; sleep 5; }
  cand=$(serve 8932 "$1" "$2" "$OUT/serve-candidate-$3.log")
  wait_ready 8932 || echo "$3: candidate did not start"
}

ref=$(serve 8931 auto 16 "$OUT/serve-reference.log")
wait_ready 8931 || { echo "reference did not start"; exit 1; }
swap_candidate fp8 1 combined
$py -m metria recipe prepare-endpoint --model-id smollm2-instruct --tokenizer "$tok" \
  --chat-template --workload "$OUT/workload.jsonl" --policy "$OUT/policy.json" \
  --reference-url-env METRIA_REFERENCE_URL --candidate-url-env METRIA_CANDIDATE_URL \
  --reference-declared kv_cache_dtype=auto --reference-declared max_num_seqs=16 \
  --candidate-declared kv_cache_dtype=fp8 --candidate-declared max_num_seqs=1 \
  --max-tokens 32 --warmup-trials 1 --measured-trials 2 --timeout 300 --staged-kld \
  --concurrency 4 --streaming-rounds 5 --slo-ttft 2 --slo-e2e 10 \
  --reliability-min-requests 50 --arrival-profile poisson --arrival-rate 4 --arrival-requests 80 \
  --arrival-seed 7 --arrival-max-in-flight 128 --arrival-tolerance 0.5 \
  --output "$OUT/combined.study.json" > "$OUT/combined.prepare.log" 2>&1
verify "$OUT/combined.study.json" combined
$py -m metria diagnose "$OUT/combined" --recipe "$OUT/combined.study.json" \
  --emit-follow-ups "$OUT/follow-ups" > "$OUT/follow-ups.log" 2>&1
echo "follow-ups exit=$?"
ls "$OUT/follow-ups"

# Deploy each follow-up's candidate from its own declaration, then verify it.
for recipe in "$OUT"/follow-ups/*.json; do
  name=$(basename "$recipe" .json)
  [ "$name" = follow-ups ] && continue
  read -r kv seqs < <($py - "$recipe" <<'PY'
import json, sys
runs = json.load(open(sys.argv[1]))["study"]["runs"]
declared = runs[-1]["runtime"]["declared"]
print(declared.get("kv_cache_dtype", "auto"), declared.get("max_num_seqs", 16))
PY
  )
  swap_candidate "$kv" "$seqs" "$name"
  verify "$recipe" "follow-$name"
done
kill "$ref" "$cand" 2>/dev/null; wait 2>/dev/null
nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total --format=csv > "$OUT/gpu.txt"
echo DIAG_QUAL_DONE
