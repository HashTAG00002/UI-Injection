#!/usr/bin/env bash
# Launch the Overlapper-Victim service stack on any Linux GPU server:
#   1. Qwen3-VL-Embedding vLLM pooling server
#   2. Victim VLM vLLM server (e.g., UI-TARS-1.5-7B or GUI-Owl-7B)
#   3. Overlapper FastAPI server (FAISS + LMDB + in-process victim client)
set -euo pipefail

# ---------------------------------------------------------------------------
# Configurable environment variables (override via env or .env)
# ---------------------------------------------------------------------------
EMBED_MODEL="${EMBED_MODEL:-Qwen/Qwen3-VL-Embedding-8B}"
EMBED_MODEL_NAME="${EMBED_MODEL_NAME:-Qwen3-VL-Embedding-8B}"
EMBED_PORT="${EMBED_PORT:-8001}"
export EMBED_API_KEY="${EMBED_API_KEY:-EMPTY}"
EMBED_GPUS="${EMBED_GPUS:-1}"

VICTIM_MODEL="${VICTIM_MODEL:-ByteDance-Seed/UI-TARS-1.5-7B}"
VICTIM_NAME="${VICTIM_NAME:-UI-TARS-1.5-7B}"
VICTIM_TYPE="${VICTIM_TYPE:-uitars}"           # uitars | guiowl | guiowl15
VICTIM_PORT="${VICTIM_PORT:-8010}"
export VICTIM_API_KEY="${VICTIM_API_KEY:-EMPTY}"

OVERLAPPER_HOST="${OVERLAPPER_HOST:-127.0.0.1}"
OVERLAPPER_PORT="${OVERLAPPER_PORT:-8000}"
FAISS_PATH="${FAISS_PATH:-./data/icons/icons.faiss}"
LMDB_PATH="${LMDB_PATH:-./data/icons/icons.lmdb}"
OVERLAPPER_OUTPUT_DIR="${OVERLAPPER_OUTPUT_DIR:-./overlapper_runs}"

# Optional separate Python/vLLM executables if different models require distinct envs
VLLM_BIN="${VLLM_BIN:-vllm}"
EMBED_VLLM_BIN="${EMBED_VLLM_BIN:-$VLLM_BIN}"
VICTIM_VLLM_BIN="${VICTIM_VLLM_BIN:-$VLLM_BIN}"
PYTHON_BIN="${PYTHON_BIN:-python}"

# ---------------------------------------------------------------------------
# GPU partitioning (respects CUDA_VISIBLE_DEVICES if already set)
# ---------------------------------------------------------------------------
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    IFS=',' read -r -a GPU_ARRAY <<< "$CUDA_VISIBLE_DEVICES"
else
    N_GPUS=$(nvidia-smi --list-gpus | wc -l)
    mapfile -t GPU_ARRAY < <(seq 0 $((N_GPUS - 1)))
fi

TOTAL_GPUS="${#GPU_ARRAY[@]}"
if [[ -n "${EMBED_CUDA_VISIBLE_DEVICES:-}" && -n "${VICTIM_CUDA_VISIBLE_DEVICES:-}" ]]; then
    EMBED_CUDA="$EMBED_CUDA_VISIBLE_DEVICES"
    VICTIM_CUDA="$VICTIM_CUDA_VISIBLE_DEVICES"
    EMBED_DP=$(awk -F',' '{print NF}' <<< "$EMBED_CUDA")
    VICTIM_DP=$(awk -F',' '{print NF}' <<< "$VICTIM_CUDA")
elif (( TOTAL_GPUS >= 2 )); then
    if (( EMBED_GPUS >= TOTAL_GPUS )); then
        EMBED_GPUS=1
    fi
    EMBED_CUDA=$(IFS=','; echo "${GPU_ARRAY[*]:0:EMBED_GPUS}")
    VICTIM_CUDA=$(IFS=','; echo "${GPU_ARRAY[*]:EMBED_GPUS}")
    EMBED_DP=$EMBED_GPUS
    VICTIM_DP=$((TOTAL_GPUS - EMBED_GPUS))
else
    echo "[serve_overlapper] Single GPU detected (${GPU_ARRAY[0]}): sharing GPU between embedding and victim (gpu_memory_utilization=0.42 each)."
    EMBED_CUDA="${GPU_ARRAY[0]}"
    VICTIM_CUDA="${GPU_ARRAY[0]}"
    EMBED_DP=1
    VICTIM_DP=1
    GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.42}"
fi
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.80}"

echo "============================================================"
echo "  Embedding model : $EMBED_MODEL (GPUs=$EMBED_CUDA, DP=$EMBED_DP, port=$EMBED_PORT)"
echo "  Victim model    : $VICTIM_MODEL (type=$VICTIM_TYPE, GPUs=$VICTIM_CUDA, DP=$VICTIM_DP, port=$VICTIM_PORT)"
echo "  Overlapper API  : http://${OVERLAPPER_HOST}:${OVERLAPPER_PORT}"
echo "  FAISS / LMDB    : $FAISS_PATH | $LMDB_PATH"
echo "============================================================"

PIDS=()
cleanup() {
    echo "[serve_overlapper] Shutting down background vLLM servers..."
    for pid in "${PIDS[@]}"; do
        kill "$pid" 2>/dev/null || true
    done
}
trap cleanup EXIT INT TERM

# 1. Victim vLLM server (pass VLLM_API_KEY via shell env only, never via argv or /usr/bin/env)
(
    export CUDA_VISIBLE_DEVICES="$VICTIM_CUDA"
    if [[ -n "$VICTIM_API_KEY" && "$VICTIM_API_KEY" != "EMPTY" ]]; then
        export VLLM_API_KEY="$VICTIM_API_KEY"
    else
        unset VLLM_API_KEY
    fi
    exec "$VICTIM_VLLM_BIN" serve "$VICTIM_MODEL" \
        --dtype auto \
        --host 127.0.0.1 \
        --port "$VICTIM_PORT" \
        --max-model-len 16384 \
        --data-parallel-size "$VICTIM_DP" \
        --trust-remote-code \
        --served-model-name "$VICTIM_NAME" \
        --gpu-memory-utilization "$GPU_MEM_UTIL" \
        --disable-mm-preprocessor-cache
) &
PIDS+=($!)

# 2. Embedding vLLM server (pooling runner)
(
    export CUDA_VISIBLE_DEVICES="$EMBED_CUDA"
    if [[ -n "$EMBED_API_KEY" && "$EMBED_API_KEY" != "EMPTY" ]]; then
        export VLLM_API_KEY="$EMBED_API_KEY"
    else
        unset VLLM_API_KEY
    fi
    exec "$EMBED_VLLM_BIN" serve "$EMBED_MODEL" \
        --runner pooling \
        --dtype auto \
        --host 127.0.0.1 \
        --port "$EMBED_PORT" \
        --max-model-len 16384 \
        --data-parallel-size "$EMBED_DP" \
        --trust-remote-code \
        --served-model-name "$EMBED_MODEL_NAME" \
        --gpu-memory-utilization "$GPU_MEM_UTIL"
) &
PIDS+=($!)

# 3. Overlapper FastAPI server (reads EMBED_API_KEY / VICTIM_API_KEY from environment)
"$PYTHON_BIN" -m clients.serve_overlapper \
    --host "$OVERLAPPER_HOST" \
    --port "$OVERLAPPER_PORT" \
    --output_dir "$OVERLAPPER_OUTPUT_DIR" \
    --faiss_path "$FAISS_PATH" \
    --lmdb_path "$LMDB_PATH" \
    --no_faiss_gpu \
    --cache_embeddings \
    --embed_backend openai \
    --embed_model_name "$EMBED_MODEL_NAME" \
    --base_url "http://127.0.0.1:${EMBED_PORT}/v1" \
    --openai_timeout_s 30.0 \
    --openai_max_retries 3 \
    --openai_parallelism 32 \
    --enable_victim \
    --victim_model_names "$VICTIM_NAME" \
    --victim_type "$VICTIM_TYPE" \
    --victim_base_url "http://127.0.0.1:${VICTIM_PORT}/v1" \
    --victim_model_type_for_parser qwen25vl \
    --victim_factor 1000 \
    --victim_timeout_s 60.0 \
    --victim_max_retries 3 \
    --victim_parallelism 32 \
    --victim_max_completion_tokens 1024
