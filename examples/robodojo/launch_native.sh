#!/usr/bin/env bash
set -euo pipefail
run=${RD_RUN:?}
model=${RD_MODEL:?}
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
action=${1:?validate or train}
[[ $action == validate || $action == train ]]
source "$repo/scripts/models/qwen3.5-27B.sh"
MODEL_ARGS[1]=slime_plugins.models.qwen3_5_vl
MODEL_ARGS[2]=get_qwen3_5_vl_model_provider
phase=${RD_PHASE:?}; [[ $phase == eight-card ]]
cards=8; tp=4; groups=2; total=285; save_interval=10; cpus=64; dataset=train; serving_fraction=0.45
out="$run/native-train/$phase"
mkdir -p "$out"
validity_args=(--dynamic-sampling-filter-path examples.robodojo.rollout_validity.keep_verified_group --data-source-path examples.robodojo.refill_source.SameLayoutSource)
training_args=(
  "${validity_args[@]}"
  --actor-num-nodes 1 --actor-num-gpus-per-node "$cards" --colocate --rollout-num-gpus "$cards" --rollout-num-gpus-per-engine 2
  --hf-checkpoint "$model" --load "$model" --save "$out/checkpoints" --save-interval "$save_interval"
  --prompt-data "$run/native-train/$dataset.jsonl" --input-key prompt --custom-generate-function-path examples.robodojo.slime_robodojo.generate
  --num-rollout "$total" --rollout-batch-size "$groups" --n-samples-per-prompt 8 --global-batch-size "$((8*groups))" --micro-batch-size 1
  --rollout-max-response-len 131072 --rollout-max-context-len 131072 --rollout-temperature 0.8 --rollout-top-p 0.95
  --sglang-router-ip 127.0.0.1 --sglang-router-port 21851 --sglang-mem-fraction-static "$serving_fraction" --sglang-context-length 131072
  --sglang-dtype bfloat16 --sglang-linear-attn-prefill-backend triton --sglang-disable-cuda-graph --sglang-mm-preprocess-cache-size-mb 256
  --tensor-model-parallel-size "$tp" --sequence-parallel --pipeline-model-parallel-size 1 --context-parallel-size 1
  --seq-length 131072 --max-position-embeddings 262144 --recompute-granularity full --recompute-method uniform --recompute-num-layers 4
  --use-dynamic-batch-size --max-tokens-per-gpu 131072 --calculate-per-token-loss --log-probs-chunk-size 512
  --advantage-estimator grpo --use-rollout-logprobs --kl-coef 0 --kl-loss-coef 0 --entropy-coef 0
  --custom-megatron-before-train-step-hook-path examples.robodojo.train_audit.before_train_step
  --optimizer adam --lr 1e-6 --lr-decay-style constant --weight-decay 0 --adam-beta1 0.9 --adam-beta2 0.98 --clip-grad 1
  --optimizer-cpu-offload --optimizer-offload-fraction 0.65 --use-precision-aware-optimizer --main-grads-dtype bf16 --overlap-cpu-optimizer-d2h-h2d
  --attention-dropout 0 --hidden-dropout 0 --attention-softmax-in-fp32 --attention-backend flash
)
echo "entry: $action; model=$model; GPU=$CUDA_VISIBLE_DEVICES"
if [[ $action == validate ]]; then
  python -B -c 'from slime.utils.arguments import parse_args; args=parse_args(); print("PARSED", {name: getattr(args,name,None) for name in ("advantage_estimator","tensor_model_parallel_size","n_samples_per_prompt","offload_rollout","offload_train","custom_generate_function_path","spec","load","rollout_max_context_len","rollout_temperature","rollout_top_p")}, flush=True)' "${MODEL_ARGS[@]}" "${training_args[@]}"
  exit
fi
ifconfig rd0 | grep -q 'inet 192.0.2.41' || exit 2
export no_proxy=localhost,127.0.0.1,192.0.2.41
ray start --head --port=21841 --node-ip-address=192.0.2.41 --num-gpus="$cards" --num-cpus="$cpus" --include-dashboard=false --disable-usage-stats --object-store-memory=5368709120 --temp-dir=/tmp/rd-ray-21841
export RAY_ADDRESS=192.0.2.41:21841
python -B "$here/ray_gpu_check.py"
python -B -m sglang_router.launch_router --host 127.0.0.1 --port 21851 --request-timeout-secs 900 --disable-circuit-breaker > "$out/router.log" 2>&1 &
router_pid=$!
for ((attempt=0; attempt<60; attempt++)); do
  if curl --noproxy '*' -sS -o /dev/null http://127.0.0.1:21851/health 2>/dev/null; then break; fi
  kill -0 "$router_pid"; sleep 1
done
entry="$repo/train.py"
if python -B -u "$entry" "${MODEL_ARGS[@]}" "${training_args[@]}"; then result=0; else result=$?; fi
printf '{"exit_code":%s,"finished_epoch":%s}\n' "$result" "$(date +%s)" > "$out/finished.tmp"
mv "$out/finished.tmp" "$out/finished.json"
exit "$result"
