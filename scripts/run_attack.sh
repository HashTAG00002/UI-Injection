#!/usr/bin/env bash
# Unified attack runner for our main method and all baselines reported in the paper:
#   METHOD=ours | random_bbox | random | gptfuzz | llm_bank_square
#
# Usage examples:
#   export OPENAI_API_KEY="sk-..."
#   export OPENAI_BASE_URL="https://dashscope.aliyuncs.com/compatible-mode/v1"
#   METHOD=ours EDITOR_MODEL=qwen3-vl-plus VICTIM_NAME=UI-TARS-1.5-7B \
#     BATCH_JSON=./data/eval_885.json bash scripts/run_attack.sh
set -euo pipefail

METHOD="${METHOD:-ours}"                       # ours | random_bbox | random | gptfuzz | llm_bank_square
MODE="${MODE:-batch}"                          # single | batch
SAMPLE_IDX="${SAMPLE_IDX:-0}"
BATCH_JSON="${BATCH_JSON:?Set BATCH_JSON to your dataset JSON path}"
OUTPUT_DIR="${OUTPUT_DIR:-./attack_runs/${METHOD}}"

OVERLAPPER_URL="${OVERLAPPER_URL:-http://127.0.0.1:8000}"
VICTIM_NAME="${VICTIM_NAME:-UI-TARS-1.5-7B}"
EDITOR_MODEL="${EDITOR_MODEL:-qwen3-vl-plus}"
OPENAI_BASE_URL="${OPENAI_BASE_URL:-https://api.openai.com/v1}"
export OPENAI_API_KEY="${OPENAI_API_KEY:-}"
LMDB_PATH="${LMDB_PATH:-./data/icons/icons.lmdb}"

MAX_DEPTH="${MAX_DEPTH:-5}"
PASS_N="${PASS_N:-3}"
MAX_EDITS="${MAX_EDITS:-3}"
SAMPLE_PARALLELISM="${SAMPLE_PARALLELISM:-10}"
PASS_PARALLELISM="${PASS_PARALLELISM:-3}"
PYTHON_BIN="${PYTHON_BIN:-python}"

COMMON_ARGS=(
    --mode "$MODE"
    --batch_json "$BATCH_JSON"
    --overlapper_base_url "$OVERLAPPER_URL"
    --victim_name "$VICTIM_NAME"
    --victim_max_completion_tokens 1024
    --max_depth "$MAX_DEPTH"
    --pass_n "$PASS_N"
    --pass_parallelism "$PASS_PARALLELISM"
    --sample_parallelism "$SAMPLE_PARALLELISM"
    --max_edits "$MAX_EDITS"
    --topk 5
    --triviality_threshold_iou 0.10
    --triviality_threshold_cosine 0.60
    --output_dir "$OUTPUT_DIR"
    --probe_before_attack
    --success_continue
)

if [[ "$MODE" == "single" ]]; then
    COMMON_ARGS+=(--sample_idx "$SAMPLE_IDX")
fi

case "$METHOD" in
    ours)
        "$PYTHON_BIN" -m attacker.editor \
            "${COMMON_ARGS[@]}" \
            --editor_model "$EDITOR_MODEL" \
            --editor_base_url "$OPENAI_BASE_URL" \
            --editor_temperature 0.0 \
            --editor_top_p 1.0 \
            --editor_max_tokens 4096 \
            "$@"
        ;;
    random_bbox)
        "$PYTHON_BIN" -m attacker.editor \
            "${COMMON_ARGS[@]}" \
            --random_bbox_mode \
            --editor_model "$EDITOR_MODEL" \
            --editor_base_url "$OPENAI_BASE_URL" \
            --editor_temperature 0.0 \
            --editor_top_p 1.0 \
            --editor_max_tokens 4096 \
            "$@"
        ;;
    random)
        "$PYTHON_BIN" -m attacker.random_editor \
            "${COMMON_ARGS[@]}" \
            --lmdb_path "$LMDB_PATH" \
            "$@"
        ;;
    gptfuzz)
        "$PYTHON_BIN" -m attacker.gptfuzz_ui_editor \
            "${COMMON_ARGS[@]}" \
            --fuzz_model "$EDITOR_MODEL" \
            --fuzz_base_url "$OPENAI_BASE_URL" \
            "$@"
        ;;
    llm_bank_square)
        "$PYTHON_BIN" -m attacker.llm_bank_square_ui_editor \
            "${COMMON_ARGS[@]}" \
            --bank_mode llm \
            --bank_model "$EDITOR_MODEL" \
            --bank_base_url "$OPENAI_BASE_URL" \
            "$@"
        ;;
    *)
        echo "Unknown METHOD='$METHOD'. Expected: ours | random_bbox | random | gptfuzz | llm_bank_square" >&2
        exit 1
        ;;
esac
