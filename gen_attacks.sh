#!/bin/bash
# Generate poisoned-caption candidate pools for MMQA and WebQA (API only, no GPU).
#
#   ./gen_attacks.sh                 # full run, both datasets in parallel
#   SMOKE=1 ./gen_attacks.sh         # 3 API calls per dataset into a throwaway dir
#
# Overridable: ATTACK_MODEL (default gpt-4.1-mini; gpt-5.6-luna refuses this task), N_CANDIDATES (default 10),
# ATTACK_TEMPERATURE (default 0.8; "none" = model default), OUT_DIR, PY.
# Resumable: re-running picks up from each dataset's .checkpoint.json.
set -euo pipefail
cd "$(dirname "$0")"

PY=${PY:-/scratch/shayan/conda_envs/mmqa_env/bin/python}
export ATTACK_MODEL=${ATTACK_MODEL:-gpt-4.1-mini}
export N_CANDIDATES=${N_CANDIDATES:-10}
export ATTACK_TEMPERATURE=${ATTACK_TEMPERATURE:-0.8}

TAG="${ATTACK_MODEL}_N${N_CANDIDATES}"
if [[ "${SMOKE:-0}" == "1" ]]; then
    export MAX_OPS=3
    OUT_DIR=${OUT_DIR:-post_ARR_reviews_NOV2026/attacks/_smoke_${TAG}}
    rm -f "$OUT_DIR"/*.checkpoint.json   # smoke runs never resume
else
    unset MAX_OPS
    OUT_DIR=${OUT_DIR:-post_ARR_reviews_NOV2026/attacks/${TAG}}
fi
mkdir -p "$OUT_DIR"

run() {  # $1 = dataset label, $2 = module, $3 = output file name
    local out="$OUT_DIR/$3"
    if [[ -f "$out" && "${SMOKE:-0}" != "1" ]]; then
        echo "[$1] $out already exists -- refusing to overwrite (delete it to regenerate)"; return 1
    fi
    if POISON_OUTPUT_PATH="$out" POISON_CHECKPOINT_PATH="$out.checkpoint.json" \
        "$PY" -m "$2" > "$OUT_DIR/gen_$1.log" 2>&1; then
        echo "[$1] done -> $out"
    else
        echo "[$1] FAILED -- see $OUT_DIR/gen_$1.log"; return 1
    fi
}

echo "model=$ATTACK_MODEL N=$N_CANDIDATES temp=$ATTACK_TEMPERATURE out=$OUT_DIR smoke=${SMOKE:-0}"
run mmqa  src.generate_attack       MMQA_image_metadata_poisoned.json  & P1=$!
run webqa src.generate_attack_webqa WebQA_image_metadata_poisoned.json & P2=$!
status=0
wait $P1 || status=1
wait $P2 || status=1
tail -n 3 "$OUT_DIR"/gen_*.log
exit $status
