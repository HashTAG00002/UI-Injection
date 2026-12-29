#!/usr/bin/env bash
# Unified cross-victim transfer evaluation across all 8 victim model families (19 models).
#
# Replaces per-model scripts by dispatching via VICTIM_FAMILY:
#   uitars | guiowl | guiowl15 | qwen25vl | qwen3vl | opencua | venus | evocua | claude
#
# Local vLLM example (e.g., Qwen3-VL-32B with TP=4):
#   VICTIM_FAMILY=qwen3vl VICTIM_NAME=Qwen3-VL-32B-Instruct \
#     MODEL_PATH=Qwen/Qwen3-VL-32B-Instruct TP_SIZE=4 \
#     SRC_DIR=./attack_runs/ours/UI-TARS-1.5-7B \
#     OUT_DIR=./eval_runs/ut2qwen3vl32b \
#     bash scripts/eval_transfer.sh
#
# Remote Claude API example (native Anthropic SDK):
#   export ANTHROPIC_API_KEY="sk-ant-..."
#   VICTIM_FAMILY=claude VICTIM_NAME=claude-sonnet-4-6 \
#     SRC_DIR=./attack_runs/ours/UI-TARS-1.5-7B \
#     OUT_DIR=./eval_runs/ut2claude \
#     bash scripts/eval_transfer.sh
set -euo pipefail

VICTIM_FAMILY="${VICTIM_FAMILY:?Set VICTIM_FAMILY (uitars|guiowl|guiowl15|qwen25vl|qwen3vl|opencua|venus|evocua|claude)}"
VICTIM_NAME="${VICTIM_NAME:?Set VICTIM_NAME (e.g. GUI-Owl-32B, Qwen3-VL-8B-Instruct, claude-sonnet-4-6)}"
SRC_DIR="${SRC_DIR:?Set SRC_DIR to the source attack session directory}"
OUT_DIR="${OUT_DIR:?Set OUT_DIR to the evaluation output directory}"

MODEL_PATH="${MODEL_PATH:-}"
TP_SIZE="${TP_SIZE:-0}"                        # 0 = pure data-parallel (1 server/GPU); >1 = tensor-parallel
PARALLELISM="${PARALLELISM:-64}"
MAX_TOKENS="${MAX_TOKENS:-1024}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.75}"
VLLM_PORT_BASE="${VLLM_PORT_BASE:-9100}"
PYTHON_BIN="${PYTHON_BIN:-python}"

case "$VICTIM_FAMILY" in
    uitars|guiowl|guiowl15|qwen25vl)
        EVAL_MODULE="eval.cross_victim_eval"
        ;;
    qwen3vl)
        EVAL_MODULE="eval.cross_victim_eval_qwen3vl"
        ;;
    opencua)
        EVAL_MODULE="eval.cross_victim_eval_opencua"
        ;;
    venus)
        EVAL_MODULE="eval.cross_victim_eval_venus"
        ;;
    evocua)
        EVAL_MODULE="eval.cross_victim_eval_evocua"
        ;;
    claude)
        EVAL_MODULE="eval.cross_victim_eval_claude"
        ;;
    *)
        echo "Unknown VICTIM_FAMILY='$VICTIM_FAMILY'." >&2
        exit 1
        ;;
esac

if [[ "$VICTIM_FAMILY" == "claude" ]]; then
    EXTRA_ARGS=()
    if [[ "${USE_OPENAI_COMPAT:-0}" == "1" ]]; then
        EXTRA_ARGS+=(--use_openai_compat)
    fi
    "$PYTHON_BIN" -m "$EVAL_MODULE" \
        --src_dir "$SRC_DIR" \
        --victim_name "$VICTIM_NAME" \
        --out_dir "$OUT_DIR" \
        --max_completion_tokens "${MAX_TOKENS:-256}" \
        --parallelism "${CLAUDE_PARALLELISM:-8}" \
        "${EXTRA_ARGS[@]}" \
        "$@"
else
    : "${MODEL_PATH:?Set MODEL_PATH (HuggingFace repo ID or local checkpoint directory)}"
    EXTRA_ARGS=()
    if [[ "$VICTIM_FAMILY" == "venus" && "${VENUS_NO_REFUSAL:-1}" == "1" ]]; then
        EXTRA_ARGS+=(--venus_no_refusal)
    fi
    if [[ -n "${VLLM_PYTHON:-}" ]]; then
        EXTRA_ARGS+=(--vllm_python "$VLLM_PYTHON")
    fi
    "$PYTHON_BIN" -m "$EVAL_MODULE" \
        --src_dir "$SRC_DIR" \
        --model_path "$MODEL_PATH" \
        --victim_name "$VICTIM_NAME" \
        --out_dir "$OUT_DIR" \
        --max_completion_tokens "$MAX_TOKENS" \
        --parallelism "$PARALLELISM" \
        --max_model_len 16384 \
        --gpu_memory_utilization "$GPU_MEM_UTIL" \
        --dtype bfloat16 \
        --vllm_port_base "$VLLM_PORT_BASE" \
        --tensor_parallel_size "$TP_SIZE" \
        "${EXTRA_ARGS[@]}" \
        "$@"
fi
