#!/usr/bin/env bash
# Rerun every experiment from scratch on the N=10 candidate pools (gen_attacks.sh output).
#
#   tmux new -s mepa
#   bash run_N10.sh --gpus 0,1            # inside tmux; detach with Ctrl-b d
#
# 1. refuses to start unless both N=10 pools are fully generated;
# 2. moves the previous (N=2) outputs -- results/, tables/, figures/, prep/poisons/ and the
#    prep DONE markers -- into $ROOT/_archive_N2_<timestamp>/ (nothing is deleted; the
#    embedding and target caches are kept and reused incrementally);
# 3. runs run_all.sh: prep (incl. target extraction for the new candidates) + all stages.
# Extra arguments are passed to run_all.sh (e.g. --gpus 0,1). If it is interrupted,
# rerun with --resume to continue without archiving again.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO"
PY="${PY:-/scratch/shayan/conda_envs/mmqa_env/bin/python}"

RESUME=0
ARGS=()
for a in "$@"; do [[ "$a" == "--resume" ]] && RESUME=1 || ARGS+=("$a"); done

ROOT="$("$PY" -c "from mmmepa import config as C; print(C.ROOT)")"
ATT="$("$PY" -c "from mmmepa import config as C; print(C.ATTACKS_DIR)")"
read -r MAIN_N < <("$PY" -c "from mmmepa import config as C; print(C.MAIN_N)")

# ---- 1. the N=10 pools must be complete -------------------------------------
if pgrep -f "python[^ ]* -m src\.generate_attack" > /dev/null; then
  echo "attack generation is still running (pgrep src.generate_attack); wait for it to finish" >&2; exit 1
fi
for f in MMQA_image_metadata_poisoned.json WebQA_image_metadata_poisoned.json; do
  [[ -s "$ATT/$f" ]] || { echo "missing $ATT/$f -- generation not finished?" >&2; exit 1; }
  [[ -e "$ATT/$f.checkpoint.json" ]] && { echo "$ATT/$f.checkpoint.json exists -- generation was interrupted; rerun gen_attacks.sh" >&2; exit 1; }
  "$PY" - "$ATT/$f" "$MAIN_N" <<'EOF' || exit 1
import json, sys
d = json.load(open(sys.argv[1])); n = int(sys.argv[2])
recs = [r for v in d.values() for r in v["poisoned"]]
models = {r.get("attack_model") for r in recs}
full = sum(len(r["poisoned_candidates"]) == n for r in recs)
print(f"{sys.argv[1].split('/')[-1]}: {len(d)} images, {len(recs)} records, "
      f"{full} with all {n} candidates, attack_model={models}")
assert models == {"gpt-4.1-mini"}, f"unexpected attack model(s): {models}"
EOF
done

# ---- 2. archive the previous outputs ----------------------------------------
if [[ $RESUME -eq 0 ]]; then
  ARCH="$ROOT/_archive_N2_$(date +%Y%m%d_%H%M%S)"
  mkdir -p "$ARCH/prep"
  for d in results tables figures; do
    [[ -e "$ROOT/$d" ]] && mv "$ROOT/$d" "$ARCH/$d"
  done
  [[ -e "$ROOT/prep/poisons" ]] && mv "$ROOT/prep/poisons" "$ARCH/prep/poisons"
  for f in "$ROOT"/prep/DONE_* "$ROOT/prep/prep_stats.json"; do [[ -e "$f" ]] && mv "$f" "$ARCH/prep/"; done
  echo "previous outputs archived to $ARCH"
else
  echo "--resume: not archiving; finished runs (DONE files) are skipped"
fi

# ---- 3. everything (prep + all stages + tables) -----------------------------
exec bash "$REPO/run_all.sh" "${ARGS[@]}"
