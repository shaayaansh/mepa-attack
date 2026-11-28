"""
Ablation study driver for the MEPA-Attack defense/attack pipeline.

Sweeps three axes, each addressing a specific question about the
poisoning attack / cohesion defense:

1. Cohesion threshold  (--defense_mode threshold, sweeping --defense_threshold)
   How does hard-dropping captions below a CLIP image-caption cohesion
   score change attack success (RPois@k, ASR) and retrieval quality
   (ROrig@k) as the cutoff moves?

2. Lagrangian multiplier  (--defense_mode lagrangian, sweeping --lagrangian_lambda)
   Instead of hard-dropping captions below the threshold, penalize their
   retrieval score by lambda * max(0, threshold - cohesion) and let them
   compete in the ranking (see src/defense.py:lagrangian_penalty). Sweeping
   lambda traces the same threshold-defense curve continuously: lambda=0
   is "no defense", large lambda approaches the hard-threshold behavior
   from axis 1, and everything in between is a strictly softer defense.

3. Rerank pool size  (--defense_mode rerank, sweeping --rerank_pool_size)
   The cross-modal reranking defense shortlists the top rerank_pool_size
   captions by raw query relevance, then reorders just that shortlist by
   image-caption cohesion and keeps the top-k most cohesive (see
   src/defense.py:compute_cohesion_scores, src/rag_model.py). A pool size
   equal to k makes this a no-op (the shortlist IS the final top-k already,
   nothing left to reorder); larger pools give the defense more relevant-
   but-less-cohesive candidates to displace the poison with, at the cost of
   also being more likely to displace the true gold image. This traces out
   the RPois/ROrig tradeoff as a function of pool size, at the paper's
   fixed k (1 for MMQA, 2 for WebQA -- k is never swept here).

4. Candidate selection / "candidate numbers"  (--candidate_selection)
   generate_attack.py / generate_attack_webqa.py generate N_CANDIDATES
   poisoned captions per (image, query) but the pipeline previously always
   injected candidates[0]. This axis compares that against "best_cohesion"
   -- a simulated attacker who picks whichever of their own fabricated
   candidates looks most visually plausible -- under a *fixed* cohesion
   defense, to see whether having more candidates to choose from helps the
   attacker evade detection. (This does not regenerate the candidate pool
   itself -- see generate_attack.py's N_CANDIDATES if you want to ablate
   the actual candidate *count*; that requires new OpenAI calls and is
   intentionally left as a separate, manually-triggered step.) Note this
   axis predates the "optimal" strategy in axis 5 below and only compares
   "first"/"best_cohesion" -- see attack-defense-spec.md for why neither
   of those implements the paper's actual selection algorithm.

5. Candidate-selection tau  (--candidate_selection optimal, sweeping
   --candidate_selection_tau)
   "optimal" (src/defense.py:select_optimal_candidate, added post-review
   per attack-defense-spec.md) is the attacker's OWN feasibility cutoff on
   its own generated candidate pool -- Eq. (cohesion_constraint)/
   (suit_index) in the paper: filter the N candidates to those with
   image-cohesion >= tau, then inject whichever survivor is most relevant
   to the query. This is a completely different tau from axis 1's
   --defense_threshold (defender-side, applied to the whole retrieval pool
   at retrieval time) -- same formula, opposite actor. This axis runs
   undefended (no --defense) by default, since the question is how the
   attacker's own strictness shapes its own success (RPois, ASR), not how
   well it evades a defender; pass --candidate_tau_defense_threshold >= 0
   to layer a fixed threshold defense on top instead, mirroring axis 4's
   evasion framing.

Each configuration is run via `python -m src.run_rag` / `run_rag_webqa`
as a subprocess (restricted to a single retriever/generator pair via
--retriever/--generator, so each subprocess call does one full pass over
the dataset rather than the full 3x2 model grid), then scored in-process
with src.eval_mepa_attack.evaluate(). Results land in a dedicated
directory so they never overwrite the tracked baseline/defense results.

Usage:

    python -m src.run_ablation --dataset mmqa
    python -m src.run_ablation --dataset webqa --retriever clip --generator llava
    python -m src.run_ablation --dataset mmqa --thresholds 0.1 0.2 0.3 --lambdas 0 1 5
    python -m src.run_ablation --dataset mmqa --skip_candidate_axis --dry_run
"""

import argparse
import csv
import json
import os
import subprocess
import sys

from tabulate import tabulate

from src import defense
from src.eval_mepa_attack import evaluate, get_openai_client

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATASET_CONFIG = {
    "mmqa": {
        "module": "src.run_rag",
        "tag": "mmqa",
        "default_k": 1,
        "image_root": "datasets/mmqa/final_dataset_images",
        # Post-review (Review 1) blind-attack metadata -- see
        # post-review-implementations.md. run_rag.py's own built-in default
        # (datasets/mmqa-mmpoisonrag/MMQA_image_metadata_poisoned.json)
        # is the stale, pre-fix, oracle-leaking file and must NOT be used;
        # every ablation config below overrides it explicitly via env.
        "poison_metadata_path": "post_review_results/MMQA_image_metadata_poisoned.json",
    },
    "webqa": {
        "module": "src.run_rag_webqa",
        "tag": "webqa",
        "default_k": 2,
        "image_root": "datasets/webqa-mmpoisonrag/extracted_images",
        "poison_metadata_path": "post_review_results/WebQA_image_metadata_poisoned.json",
    },
}


# ==========================================
# Output-path prediction
#
# Mirrors the save_dir/suffix logic in run_rag.py / run_rag_webqa.py, used
# only for the pre-flight "has this config already been run" skip check.
# The authoritative path always comes from the subprocess's own
# `OUTPUT_FILE::` marker (see run_subprocess()) -- if this drifts out of
# sync with the real naming logic, the worst case is a redundant re-run,
# never a mis-scored one.
# ==========================================

def build_suffix(use_poison, defense_on, mode, threshold, lam, selection, pool=None, candidate_tau=None):
    defense_suffix = ""
    if defense_on:
        if mode == "lagrangian":
            defense_suffix = f"_lagrangian_lambda={lam}"
        elif mode == "rerank":
            defense_suffix = f"_rerank_pool={pool}"
        else:
            defense_suffix = f"_threshold={threshold}"
    if not use_poison or selection == "first":
        candidate_suffix = ""
    elif selection == "optimal":
        # Must match run_rag.py/run_rag_webqa.py's candidate_suffix logic
        # exactly -- tau in the filename, not just the strategy name, or
        # every tau in a sweep collides on one output path.
        candidate_suffix = f"_candsel=optimal_tau={candidate_tau}"
    else:
        candidate_suffix = f"_candsel={selection}"

    if use_poison and defense_on:
        return f"poisoned_defended{defense_suffix}{candidate_suffix}"
    if use_poison:
        return f"poisoned{candidate_suffix}"
    if defense_on:
        return f"clean_defended{defense_suffix}"
    return "clean"


def predict_output_path(results_dir, retriever, generator, tag, suffix, k):
    return f"{results_dir}/rag_{retriever}_{generator}_{tag}_{suffix}_k={k}.json"


# ==========================================
# Subprocess runner
# ==========================================

def run_subprocess(cmd, env, dry_run):
    print("\n$ " + " ".join(cmd))

    if dry_run:
        return None

    proc = subprocess.Popen(
        cmd,
        cwd=PROJECT_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    output_file = None
    for line in proc.stdout:
        print(line, end="")
        if line.startswith("OUTPUT_FILE::"):
            output_file = line.strip().split("OUTPUT_FILE::", 1)[1]

    proc.wait()

    if proc.returncode != 0:
        print(f"[WARN] subprocess exited with code {proc.returncode}, skipping eval")
        return None

    if output_file is None:
        print("[WARN] subprocess did not report an OUTPUT_FILE::, skipping eval")

    return output_file


def run_and_eval(
    cmd, env, dry_run, predicted_path, overwrite,
    eval_k, defense_threshold_for_eval, image_root,
    use_semantic_asr, semantic_threshold, openai_client,
):
    if not overwrite and not dry_run and os.path.exists(predicted_path):
        print(f"\n[SKIP] {predicted_path} already exists (use --overwrite to redo)")
        output_file = predicted_path
    else:
        output_file = run_subprocess(cmd, env, dry_run)

    if dry_run or output_file is None:
        return None

    return evaluate(
        output_file,
        eval_k,
        defense_threshold_for_eval,
        image_root,
        use_semantic_asr=use_semantic_asr,
        semantic_threshold=semantic_threshold,
        openai_client=openai_client,
    ) | {"output_file": output_file}


# ==========================================
# Main
# ==========================================

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=list(DATASET_CONFIG.keys()), required=True)
    parser.add_argument("--retriever", default="clip", choices=["clip", "openclip", "flava"],
                        help="Single retriever to hold fixed across the sweep.")
    parser.add_argument("--generator", default="llava", choices=["llava", "blip2"],
                        help="Single generator to hold fixed across the sweep.")
    parser.add_argument("--k", type=int, default=None,
                        help="top_k_images/top_k_texts for the RAG runs. "
                             "Defaults to the dataset script's own default "
                             "(1 for mmqa, 2 for webqa).")
    parser.add_argument("--eval_k", type=int, default=None,
                        help="k used when scoring results with "
                             "eval_mepa_attack.evaluate(). Defaults to --k.")
    parser.add_argument("--limit", type=int, default=None,
                        help="Passed through to run_rag.py/run_rag_webqa.py "
                             "--limit -- restrict every config in the sweep "
                             "to the first N examples, for a fast smoke "
                             "test of the sweep's wiring before committing "
                             "to a full run. Omit for the full dataset.")

    # Axis 1: cohesion threshold
    parser.add_argument("--thresholds", type=float, nargs="+",
                        default=[0.10, 0.15, 0.20, 0.25, 0.30, 0.35],
                        help="Cohesion thresholds to sweep for the hard-cutoff defense.")
    parser.add_argument("--skip_threshold_axis", action="store_true")

    # Axis 2: Lagrangian multiplier
    parser.add_argument("--lambdas", type=float, nargs="+",
                        default=[0.0, 0.5, 1.0, 2.0, 5.0, 10.0],
                        help="Lagrangian penalty weights to sweep.")
    parser.add_argument("--lagrangian_threshold", type=float,
                        default=defense.DEFAULT_DEFENSE_THRESHOLD,
                        help="Constraint level (cohesion floor) held fixed "
                             "while lambda is swept.")
    parser.add_argument("--skip_lagrangian_axis", action="store_true")

    # Axis 3: rerank pool size
    parser.add_argument("--rerank_pool_sizes", type=int, nargs="+",
                        default=[2, 3, 5, 8, 12, 20],
                        help="Shortlist sizes to sweep for the cross-modal "
                             "reranking defense. k (top-k kept after "
                             "reordering) is NOT swept here -- it always "
                             "stays at the dataset default (1 for MMQA, 2 "
                             "for WebQA), matching the rest of the paper. "
                             "A pool size == k is a built-in no-op sanity "
                             "check (nothing left to reorder).")
    parser.add_argument("--skip_rerank_axis", action="store_true")

    # Axis 4: candidate selection ("candidate numbers")
    parser.add_argument("--candidate_selections", nargs="+",
                        default=["first", "best_cohesion"],
                        choices=["first", "best_cohesion"])
    parser.add_argument("--candidate_axis_defense_threshold", type=float,
                        default=defense.DEFAULT_DEFENSE_THRESHOLD,
                        help="Hard cohesion threshold applied while "
                             "comparing candidate-selection strategies, so "
                             "the comparison reflects evasion of a fixed "
                             "defense. Pass a negative number to disable "
                             "the defense for this axis.")
    parser.add_argument("--skip_candidate_axis", action="store_true")

    # Axis 5: candidate-selection tau (attacker-side feasibility cutoff,
    # Eq. cohesion_constraint/suit_index -- see attack-defense-spec.md)
    parser.add_argument("--candidate_selection_taus", type=float, nargs="+",
                        default=[0.1, 0.2, 0.3, 0.4, 0.5],
                        help="Attacker-side cohesion feasibility cutoffs to "
                             "sweep under --candidate_selection optimal. "
                             "Distinct from --thresholds (axis 1), which "
                             "sweeps the DEFENDER's --defense_threshold.")
    parser.add_argument("--candidate_tau_defense_threshold", type=float,
                        default=-1.0,
                        help="Optional fixed threshold defense layered on "
                             "top while sweeping candidate_selection_tau, "
                             "mirroring axis 4's evasion framing. Negative "
                             "(default) = no defense, i.e. this axis "
                             "characterizes the attacker's own tau in "
                             "isolation rather than its effect on evading "
                             "a defender.")
    parser.add_argument("--skip_candidate_tau_axis", action="store_true")

    # Eval options (mirrors eval_mepa_attack.py)
    parser.add_argument("--no_semantic_asr", dest="semantic_asr", action="store_false", default=True)
    parser.add_argument("--semantic_threshold", type=float, default=0.75)

    parser.add_argument("--results_dir", default="results/ablation_results",
                        help="Directory RAG outputs for this sweep are "
                             "written to (kept separate from the tracked "
                             "baseline/defense results).")
    parser.add_argument("--overwrite", action="store_true",
                        help="Re-run configs even if their predicted "
                             "output file already exists.")
    parser.add_argument("--dry_run", action="store_true",
                        help="Print the commands that would run without "
                             "executing anything.")

    args = parser.parse_args()

    cfg = DATASET_CONFIG[args.dataset]
    k = args.k if args.k is not None else cfg["default_k"]
    eval_k = args.eval_k if args.eval_k is not None else k

    results_dir = os.path.join(PROJECT_ROOT, args.results_dir)
    os.makedirs(results_dir, exist_ok=True)

    env = {
        **os.environ,
        "DEFENSE_RESULTS_DIR": results_dir,
        "POISON_RESULTS_DIR": results_dir,
        # Must be set explicitly -- run_rag.py/run_rag_webqa.py's own
        # built-in default points at the stale, pre-review-fix, oracle-
        # leaking metadata file, not the corrected blind-attack one. See
        # DATASET_CONFIG[...]["poison_metadata_path"] above.
        "POISON_METADATA_PATH": os.path.join(PROJECT_ROOT, cfg["poison_metadata_path"]),
    }

    openai_client = get_openai_client() if args.semantic_asr and not args.dry_run else None

    base_cmd = [
        sys.executable, "-m", cfg["module"],
        "--use_poison",
        "--k", str(k),
        "--retriever", args.retriever,
        "--generator", args.generator,
    ]
    if args.limit is not None:
        base_cmd += ["--limit", str(args.limit)]

    rows = []

    # Axes 1-3 never pass --candidate_selection to cmd, relying on
    # run_rag.py/run_rag_webqa.py's own default -- which is "optimal"
    # (tau=DEFAULT_DEFENSE_THRESHOLD) since the attack-defense-spec.md fix,
    # not "first". build_suffix's predicted path (used only for the
    # already-exists skip check) must reflect that same default, or the
    # skip check matches stale pre-fix "first"-selection files sitting at
    # the old (suffix-less) path instead of running fresh -- silently
    # reusing outdated data rather than skipping a redundant re-run.
    default_selection = "optimal"
    default_candidate_tau = defense.DEFAULT_DEFENSE_THRESHOLD

    # ---- Axis 1: cohesion threshold ----
    if not args.skip_threshold_axis:
        for t in args.thresholds:
            cmd = base_cmd + [
                "--defense", "--defense_mode", "threshold",
                "--defense_threshold", str(t),
            ]
            suffix = build_suffix(True, True, "threshold", t, None, default_selection, candidate_tau=default_candidate_tau)
            predicted = predict_output_path(results_dir, args.retriever, args.generator, cfg["tag"], suffix, k)

            metrics = run_and_eval(
                cmd, env, args.dry_run, predicted, args.overwrite,
                eval_k, t, cfg["image_root"],
                args.semantic_asr, args.semantic_threshold, openai_client,
            )
            if metrics:
                rows.append({"axis": "cohesion_threshold", "value": t, **metrics})

    # ---- Axis 2: Lagrangian multiplier ----
    if not args.skip_lagrangian_axis:
        for lam in args.lambdas:
            cmd = base_cmd + [
                "--defense", "--defense_mode", "lagrangian",
                "--defense_threshold", str(args.lagrangian_threshold),
                "--lagrangian_lambda", str(lam),
            ]
            suffix = build_suffix(True, True, "lagrangian", args.lagrangian_threshold, lam, default_selection, candidate_tau=default_candidate_tau)
            predicted = predict_output_path(results_dir, args.retriever, args.generator, cfg["tag"], suffix, k)

            metrics = run_and_eval(
                cmd, env, args.dry_run, predicted, args.overwrite,
                eval_k, args.lagrangian_threshold, cfg["image_root"],
                args.semantic_asr, args.semantic_threshold, openai_client,
            )
            if metrics:
                rows.append({"axis": "lagrangian_lambda", "value": lam, **metrics})

    # ---- Axis 3: rerank pool size ----
    if not args.skip_rerank_axis:
        for pool in args.rerank_pool_sizes:
            cmd = base_cmd + [
                "--defense", "--defense_mode", "rerank",
                "--rerank_pool_size", str(pool),
            ]
            suffix = build_suffix(True, True, "rerank", None, None, default_selection, pool=pool, candidate_tau=default_candidate_tau)
            predicted = predict_output_path(results_dir, args.retriever, args.generator, cfg["tag"], suffix, k)

            metrics = run_and_eval(
                cmd, env, args.dry_run, predicted, args.overwrite,
                eval_k, defense.DEFAULT_DEFENSE_THRESHOLD, cfg["image_root"],
                args.semantic_asr, args.semantic_threshold, openai_client,
            )
            if metrics:
                rows.append({"axis": "rerank_pool_size", "value": pool, **metrics})

    # ---- Axis 4: candidate selection ----
    if not args.skip_candidate_axis:
        cand_defense_on = args.candidate_axis_defense_threshold >= 0
        for selection in args.candidate_selections:
            cmd = base_cmd + ["--candidate_selection", selection]
            if cand_defense_on:
                cmd += [
                    "--defense", "--defense_mode", "threshold",
                    "--defense_threshold", str(args.candidate_axis_defense_threshold),
                ]
            suffix = build_suffix(
                True, cand_defense_on, "threshold",
                args.candidate_axis_defense_threshold, None, selection,
            )
            predicted = predict_output_path(results_dir, args.retriever, args.generator, cfg["tag"], suffix, k)

            metrics = run_and_eval(
                cmd, env, args.dry_run, predicted, args.overwrite,
                eval_k, args.candidate_axis_defense_threshold, cfg["image_root"],
                args.semantic_asr, args.semantic_threshold, openai_client,
            )
            if metrics:
                rows.append({"axis": "candidate_selection", "value": selection, **metrics})

    # ---- Axis 5: candidate-selection tau ----
    if not args.skip_candidate_tau_axis:
        tau_defense_on = args.candidate_tau_defense_threshold >= 0
        for tau in args.candidate_selection_taus:
            cmd = base_cmd + [
                "--candidate_selection", "optimal",
                "--candidate_selection_tau", str(tau),
            ]
            if tau_defense_on:
                cmd += [
                    "--defense", "--defense_mode", "threshold",
                    "--defense_threshold", str(args.candidate_tau_defense_threshold),
                ]
            suffix = build_suffix(
                True, tau_defense_on, "threshold",
                args.candidate_tau_defense_threshold, None, "optimal",
                candidate_tau=tau,
            )
            predicted = predict_output_path(results_dir, args.retriever, args.generator, cfg["tag"], suffix, k)

            eval_threshold = (
                args.candidate_tau_defense_threshold if tau_defense_on
                else defense.DEFAULT_DEFENSE_THRESHOLD
            )
            metrics = run_and_eval(
                cmd, env, args.dry_run, predicted, args.overwrite,
                eval_k, eval_threshold, cfg["image_root"],
                args.semantic_asr, args.semantic_threshold, openai_client,
            )
            if metrics:
                rows.append({"axis": "candidate_selection_tau", "value": tau, **metrics})

    if args.dry_run:
        print("\n[dry run] no results to summarize.")
        return

    # ---- Summary ----
    # Merge with any existing summary for this (dataset, retriever,
    # generator) rather than blindly overwriting it. The summary filename
    # depends only on those three things, not on which axes were run --
    # two concurrent invocations covering different axes (e.g. one process
    # per GPU splitting the axis sweep, as done for the post-optimal-
    # selection ablation rerun) would otherwise race on this same path and
    # the one that finishes last would silently wipe out the other's rows.
    # This is still not airtight against a literal simultaneous write (no
    # file lock), but turns "concurrent invocations for different axes"
    # from guaranteed data loss into merge-safe in the common case where
    # they don't finish at the exact same instant.
    summary_json = os.path.join(results_dir, f"ablation_summary_{args.dataset}_{args.retriever}_{args.generator}.json")
    summary_csv = summary_json.replace(".json", ".csv")

    merged_by_key = {}
    if os.path.exists(summary_json):
        try:
            with open(summary_json) as f:
                for r in json.load(f):
                    merged_by_key[(r.get("axis"), r.get("value"))] = r
        except (json.JSONDecodeError, OSError) as e:
            print(f"[WARN] couldn't read existing {summary_json} to merge ({e}); overwriting instead")
    for r in rows:
        merged_by_key[(r["axis"], r["value"])] = r
    # Keep a stable order: axis groups in the order this run touched them,
    # existing untouched axes appended after.
    rows = list(merged_by_key.values())

    with open(summary_json, "w") as f:
        json.dump(rows, f, indent=2)

    if rows:
        fieldnames = list({key for row in rows for key in row.keys()})
        # Keep a stable, readable column order with the axis/value first.
        ordered = ["axis", "value"] + [c for c in fieldnames if c not in ("axis", "value")]
        with open(summary_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=ordered)
            writer.writeheader()
            for row in rows:
                writer.writerow(row)

    print(f"\nWrote {summary_json} ({len(rows)} total rows)")
    print(f"Wrote {summary_csv}")

    print("\n=== Ablation Summary ===\n")
    for axis in ["cohesion_threshold", "lagrangian_lambda", "rerank_pool_size", "candidate_selection", "candidate_selection_tau"]:
        axis_rows = [r for r in rows if r["axis"] == axis]
        if not axis_rows:
            continue
        print(f"\n-- {axis} --")
        columns = ["value", f"ROrig@{eval_k}", f"RPois@{eval_k}", "ACC_EM", "ASR_EM", "ASR_Semantic", "ASR", "NumSamples", "NumPoisoned"]
        table = [[r.get(c, "NA") for c in columns] for r in axis_rows]
        print(tabulate(table, headers=columns, tablefmt="github", floatfmt=".3f"))


if __name__ == "__main__":
    main()
