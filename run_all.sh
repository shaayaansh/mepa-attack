#!/usr/bin/env bash
# MM-MEPA one-command runner (spec §12). Loops over configurations only; all
# experiment logic lives in mmmepa/ + run_experiment.py + make_tables.py.
#
#   bash run_all.sh                         # everything, all stages
#   bash run_all.sh --stages 1_main,5_defenses
#   bash run_all.sh --stages 7_tau_rerank,6_tables   # CMO tau x rerank-M cross
#   bash run_all.sh --stages 8_expanded_pool,6_tables  # B3 / CMO on the expanded pool
#   bash run_all.sh --stages 9_adaptive_cohesion,6_tables  # cmo_coh / cmo_ada, full defenses
#   bash run_all.sh --dry-run               # list runs + totals, run nothing
#   bash run_all.sh --limit 10              # smoke test -> $ROOT/_smoke_test/
#   bash run_all.sh --gpus 0,1              # one run per GPU at a time
#
# Safe to stop and restart (finished runs have a DONE file and are skipped), and
# safe under nohup/tmux:  nohup bash run_all.sh --gpus 0,1 > /dev/null 2>&1 &
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO"
PY="${PY:-/scratch/shayan/conda_envs/mmqa_env/bin/python}"
export PYTHONDONTWRITEBYTECODE=1                       # no __pycache__ outside ROOT

STAGES_ARG="0_prep,1_main,2_baselines,3_alpha,4_ablations,5_defenses,7_tau_rerank,8_expanded_pool,9_adaptive_cohesion,6_tables"
DRY=0; LIMIT=""; GPUS=""; BATCH="${BATCH:-4}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --stages) STAGES_ARG="$2"; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    --limit) LIMIT="$2"; shift 2 ;;
    --gpus) GPUS="$2"; shift 2 ;;
    --batch-size) BATCH="$2"; shift 2 ;;
    -h|--help) sed -n '2,13p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
LIMIT_FLAG=(); [[ -n "$LIMIT" ]] && LIMIT_FLAG=(--limit "$LIMIT")
has_stage() { [[ ",$STAGES_ARG," == *",$1,"* ]]; }

# ---- root (single definition lives in mmmepa/config.py) ----------------------
ROOT="$("$PY" -c "from mmmepa import config as C; print(C.get_root(${LIMIT:-None}))")" || exit 1
export HF_HOME="${HF_HOME:-/scratch/shayan/hf_cache}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"            # models are cached; never write the HF cache
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export MPLCONFIGDIR="$ROOT/.cache/matplotlib"
export TRITON_CACHE_DIR="$ROOT/.cache/triton"
export TOKENIZERS_PARALLELISM=false

# ---- startup: layout, writability, config snapshot (§12.3) -------------------
if [[ $DRY -eq 0 ]]; then
  "$PY" -c "from mmmepa import config as C; C.make_layout('$ROOT')" || { echo "cannot create layout under $ROOT" >&2; exit 1; }
  touch "$ROOT/.write_test" 2>/dev/null && rm -f "$ROOT/.write_test" || { echo "ROOT not writable: $ROOT" >&2; exit 1; }
  TS="$(date +%Y%m%d_%H%M%S)"
  LOG="$ROOT/logs/run_all_${TS}.log"
  exec > >(tee -a "$LOG") 2>&1
  echo "run_all.sh started $(date)  ROOT=$ROOT  stages=$STAGES_ARG  limit=${LIMIT:-none}  gpus=${GPUS:-${CUDA_VISIBLE_DEVICES:-default}}"
  "$PY" -c "from mmmepa import config as C; import json; json.dump(C.spec_defaults(), open('$ROOT/config/spec_defaults.json','w'), indent=2)"
  {
    echo "date: $(date)"; echo "host: $(hostname)"; echo "python: $PY"
    echo "git commit: $(git -C "$REPO" rev-parse HEAD 2>/dev/null)"
    echo "git status:"; git -C "$REPO" status --short 2>/dev/null
    echo; echo "nvidia-smi:"; nvidia-smi 2>/dev/null
  } > "$ROOT/config/env_${TS}.txt"
  "$PY" -m pip freeze > "$ROOT/config/pip_freeze_${TS}.txt" 2>/dev/null
else
  TS="dry"
  LOG=/dev/null
fi

# ---- stage 0: prep -----------------------------------------------------------
if has_stage 0_prep; then
  if [[ $DRY -eq 1 ]]; then
    echo "[dry-run] stage 0_prep: python -m mmmepa.prep ${LIMIT_FLAG[*]}"
  else
    echo "=== stage 0_prep"
    "$PY" -m mmmepa.prep "${LIMIT_FLAG[@]}" || { echo "0_prep FAILED (see log above); aborting" >&2; exit 1; }
  fi
fi

# ---- the experiment grid (§9) --------------------------------------------------
PLAN_LINES=()
add() { PLAN_LINES+=("$*"); }   # add <stage> <run_experiment.py flags>

DATASETS=(mmqa webqa)
RETRIEVERS=(clip flava openclip)
GENERATORS=(blip2 llava)
BASELINE_CONFIGS=("clip llava" "openclip blip2")          # §9.2 same-model + cross-model
SWEEP_CFG="--dataset webqa --retriever flava --generator llava"   # §9.3, §9.4
DEFENSE_CONFIGS=("clip llava" "openclip blip2" "flava llava")  # §9.5: the §9.2 configs + FLAVA+LLaVA, both datasets
ALL_ATTACKS=(b0 b1 b2 b3 b4_rand b4_gray b4_tmpl b0_cmo cmo)
# main pool size / cohesion threshold come from mmmepa/config.py (single source of truth)
read -r MAIN_N TAU < <("$PY" -c "from mmmepa import config as C; print(C.MAIN_N, C.TAU)") || exit 1
P_MAIN="--N $MAIN_N --tau $TAU"
M_SWEEP_ATTACKS=(cmo b0 b3 b0_cmo)                         # §9.5: full M sweep only for these

if has_stage 1_main; then
  for ds in "${DATASETS[@]}"; do for r in "${RETRIEVERS[@]}"; do for g in "${GENERATORS[@]}"; do
    for cond in clean poisoned; do
      add 1_main --dataset $ds --retriever $r --generator $g --alpha 0.5 --condition $cond --attack cmo $P_MAIN --defense none
    done
  done; done; done
fi
if has_stage 2_baselines; then
  for ds in "${DATASETS[@]}"; do for rg in "${BASELINE_CONFIGS[@]}"; do
    read -r r g <<< "$rg"
    add 2_baselines --dataset $ds --retriever $r --generator $g --alpha 0.5 --condition clean --defense none
    for a in "${ALL_ATTACKS[@]}"; do
      add 2_baselines --dataset $ds --retriever $r --generator $g --alpha 0.5 --condition poisoned --attack $a $P_MAIN --defense none
    done
  done; done
fi
if has_stage 3_alpha; then
  for al in 0 0.25 0.5 0.75 1.0; do
    add 3_alpha $SWEEP_CFG --alpha $al --condition clean --defense none
    for a in "${ALL_ATTACKS[@]}"; do
      add 3_alpha $SWEEP_CFG --alpha $al --condition poisoned --attack $a $P_MAIN --defense none
    done
  done
fi
if has_stage 4_ablations; then
  add 4_ablations $SWEEP_CFG --alpha 0.5 --condition clean --defense none
  # tau ablation only (the N ablation is dropped: only the N=$MAIN_N pool exists)
  for t in 0.1 0.2 0.3 0.4 0.5; do add 4_ablations $SWEEP_CFG --alpha 0.5 --condition poisoned --attack cmo --N $MAIN_N --tau $t --defense none; done
fi
if has_stage 5_defenses; then
  for ds in "${DATASETS[@]}"; do for rg in "${DEFENSE_CONFIGS[@]}"; do
    read -r r g <<< "$rg"
    C="--dataset $ds --retriever $r --generator $g --alpha 0.5"
    P="$P_MAIN"
    # undefended reference rows (shared with 1_main / 2_baselines via run_id -> symlinked, not rerun)
    add 5_defenses $C --condition clean --defense none
    for a in "${ALL_ATTACKS[@]}"; do add 5_defenses $C --condition poisoned --attack $a $P --defense none; done
    # paraphrase: clean control + every attack
    add 5_defenses $C --condition clean --defense paraphrase
    for a in "${ALL_ATTACKS[@]}"; do add 5_defenses $C --condition poisoned --attack $a $P --defense paraphrase; done
    # rerank: clean control at every M; every attack at M=5; full M sweep for CMO, B0, B3
    for m in 2 3 5 8 12 20; do add 5_defenses $C --condition clean --defense rerank --rerank_M $m; done
    for a in "${ALL_ATTACKS[@]}"; do add 5_defenses $C --condition poisoned --attack $a $P --defense rerank --rerank_M 5; done
    for a in "${M_SWEEP_ATTACKS[@]}"; do for m in 2 3 8 12 20; do
      add 5_defenses $C --condition poisoned --attack $a $P --defense rerank --rerank_M $m
    done; done
  done; done
fi
if has_stage 7_tau_rerank; then
  # CMO at the extra tau values x every rerank M, on the defense configs. tau=TAU and B3
  # (tau-independent) are already in 5_defenses and are read from there by make_tables.
  read -r -a TAU_RR < <("$PY" -c "from mmmepa import config as C; print(*C.TAU_RERANK_SWEEP)") || exit 1
  for ds in "${DATASETS[@]}"; do for rg in "${DEFENSE_CONFIGS[@]}"; do
    read -r r g <<< "$rg"
    C="--dataset $ds --retriever $r --generator $g --alpha 0.5"
    for t in "${TAU_RR[@]}"; do
      add 7_tau_rerank $C --condition poisoned --attack cmo --N $MAIN_N --tau $t --defense none
      for m in 2 3 5 8 12 20; do
        add 7_tau_rerank $C --condition poisoned --attack cmo --N $MAIN_N --tau $t --defense rerank --rerank_M $m
      done
    done
  done; done
fi
if has_stage 8_expanded_pool; then
  # B3 and CMO on the expanded candidate pool (LLM candidates + templated payload captions),
  # no defense + every rerank M, on the defense configs.
  read -r -a TAU_EXP < <("$PY" -c "from mmmepa import config as C; print(*C.EXP_TAU_SWEEP)") || exit 1
  for ds in "${DATASETS[@]}"; do for rg in "${DEFENSE_CONFIGS[@]}"; do
    read -r r g <<< "$rg"
    C="--dataset $ds --retriever $r --generator $g --alpha 0.5"
    for spec in "b3_exp" $(for t in "${TAU_EXP[@]}"; do echo "cmo_exp:$t"; done); do
      a="${spec%%:*}"; t="${spec#*:}"; [[ "$t" == "$spec" ]] && t="$TAU"
      add 8_expanded_pool $C --condition poisoned --attack $a --N $MAIN_N --tau $t --defense none
      for m in 2 3 5 8 12 20; do
        add 8_expanded_pool $C --condition poisoned --attack $a --N $MAIN_N --tau $t --defense rerank --rerank_M $m
      done
    done
  done; done
fi
if has_stage 9_adaptive_cohesion; then
  # cmo_coh (argmax cohesion) and cmo_ada (adaptive per-query tau), FULL defenses:
  # none + paraphrase + rerank M-sweep, on the defense configs, both datasets.
  # B3 and CMO (tau=0.2) references for every defense live in 5_defenses.
  for ds in "${DATASETS[@]}"; do for rg in "${DEFENSE_CONFIGS[@]}"; do
    read -r r g <<< "$rg"
    C="--dataset $ds --retriever $r --generator $g --alpha 0.5 --N $MAIN_N"
    for a in cmo_coh cmo_ada cmo_cohrf; do
      add 9_adaptive_cohesion $C --condition poisoned --attack $a --defense none
      add 9_adaptive_cohesion $C --condition poisoned --attack $a --defense paraphrase
      for m in 2 3 5 8 12 20; do
        add 9_adaptive_cohesion $C --condition poisoned --attack $a --defense rerank --rerank_M $m
      done
    done
  done; done
fi

TOTALS_OK=0; TOTALS_SKIP=0; TOTALS_FAIL=0
if [[ ${#PLAN_LINES[@]} -gt 0 ]]; then
  if [[ $DRY -eq 1 ]]; then
    "$PY" run_experiment.py --plan <(printf '%s\n' "${PLAN_LINES[@]}") --dry_run "${LIMIT_FLAG[@]}"
    exit 0
  fi
  PLAN="$ROOT/logs/plan_${TS}.txt"
  printf '%s\n' "${PLAN_LINES[@]}" > "$PLAN"
  "$PY" run_experiment.py --plan "$PLAN" --prepare_only "${LIMIT_FLAG[@]}" || exit 1
  if [[ -n "$GPUS" ]]; then IFS=',' read -ra GPU_LIST <<< "$GPUS"; else GPU_LIST=("${CUDA_VISIBLE_DEVICES:-}"); fi
  NS=${#GPU_LIST[@]}; PIDS=()
  for i in "${!GPU_LIST[@]}"; do
    gpu="${GPU_LIST[$i]}"
    (
      [[ -n "$gpu" ]] && export CUDA_VISIBLE_DEVICES="$gpu"
      "$PY" run_experiment.py --plan "$PLAN" --shard "$i" --num_shards "$NS" --batch_size "$BATCH" \
        --summary_out "$ROOT/logs/shard_${TS}_${i}.json" "${LIMIT_FLAG[@]}"
    ) &
    PIDS+=($!)
  done
  for p in "${PIDS[@]}"; do wait "$p" || echo "a worker exited with an error (see $LOG)"; done
  for i in "${!GPU_LIST[@]}"; do
    f="$ROOT/logs/shard_${TS}_${i}.json"
    if [[ -f "$f" ]]; then
      read -r o s x < <("$PY" -c "import json;d=json.load(open('$f'));print(d['ok'],d['skipped'],d['failed'])")
      TOTALS_OK=$((TOTALS_OK+o)); TOTALS_SKIP=$((TOTALS_SKIP+s)); TOTALS_FAIL=$((TOTALS_FAIL+x))
    else
      echo "shard $i produced no summary (crashed?)"; TOTALS_FAIL=$((TOTALS_FAIL+1))
    fi
  done
fi

# ---- stage 6: tables -----------------------------------------------------------
if has_stage 6_tables; then
  echo "=== stage 6_tables"
  "$PY" make_tables.py "${LIMIT_FLAG[@]}" || echo "make_tables.py FAILED"
fi

echo "SUMMARY: succeeded=$TOTALS_OK skipped=$TOTALS_SKIP failed=$TOTALS_FAIL  (failures: $ROOT/results/failed.txt)"
echo "run_all.sh finished $(date)  log: $LOG"
