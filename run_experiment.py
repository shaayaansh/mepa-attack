#!/usr/bin/env python
"""Run ONE MM-MEPA configuration (§12.1), or a plan of configurations.

Single run:
    python run_experiment.py --dataset webqa --retriever flava --generator llava \
        --alpha 0.5 --condition poisoned --attack cmo --N 2 --tau 0.2 \
        --defense none --seed 0 [--out_dir DIR] [--limit 10]

Plan mode (used by run_all.sh; each plan line is "<stage> <single-run flags>"):
    python run_experiment.py --plan plan.txt --dry_run         # list unique runs
    python run_experiment.py --plan plan.txt --prepare_only    # dirs + cross-stage symlinks
    python run_experiment.py --plan plan.txt --shard 0 --num_shards 2
Runs are grouped by (stage, generator, retriever) so each model pair loads once;
finished runs (results/<stage>/<run_id>/DONE) are skipped; failures are appended to
results/failed.txt and the next run continues.
"""
import argparse
import contextlib
import json
import os
import shlex
import sys
import time
import traceback

from mmmepa import config as C


def single_parser():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--dataset", choices=list(C.DATASETS))
    ap.add_argument("--retriever", choices=list(C.RETRIEVERS))
    ap.add_argument("--generator", choices=list(C.GENERATORS))
    ap.add_argument("--alpha", type=float, default=C.ALPHA)
    ap.add_argument("--condition", choices=["clean", "poisoned"], default="poisoned")
    ap.add_argument("--attack", choices=C.ATTACKS, default="cmo")
    ap.add_argument("--N", type=int, default=C.MAIN_N)
    ap.add_argument("--tau", type=float, default=C.TAU)
    ap.add_argument("--defense", choices=C.DEFENSES, default="none")
    ap.add_argument("--rerank_M", type=int, default=C.RERANK_M)
    ap.add_argument("--seed", type=int, default=C.SEED)
    return ap


CFG_KEYS = ["dataset", "retriever", "generator", "alpha", "condition", "attack", "N", "tau",
            "defense", "rerank_M", "seed"]


def cfg_from(ns):
    return {k: getattr(ns, k) for k in CFG_KEYS}


def fmt_time(s):
    s = int(s)
    return f"{s // 3600}h{s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"


# ---------------------------------------------------------------------------
def read_plan(path):
    sp = single_parser()
    runs, seen = [], {}
    for ln, line in enumerate(open(path), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        stage, *flags = shlex.split(line)
        assert stage in C.STAGES, f"plan line {ln}: bad stage {stage}"
        cfg = C.canonical_config(**cfg_from(sp.parse_args(flags)))
        rid = C.run_id_of(cfg)
        if rid in seen:
            first = seen[rid]
            if first["stage"] != stage and stage not in first["also"]:
                first["also"].append(stage)
            continue
        r = {"stage": stage, "run_id": rid, "cfg": cfg, "also": []}
        seen[rid] = r
        runs.append(r)
    order = {s: i for i, s in enumerate(C.STAGES)}
    runs.sort(key=lambda r: (order[r["stage"]], r["cfg"]["generator"], r["cfg"]["retriever"],
                             r["cfg"]["dataset"], r["run_id"]))
    return runs


def run_dir_of(root, r):
    return os.path.join(root, "results", r["stage"], r["run_id"])


def prepare(root, runs):
    for r in runs:
        d = run_dir_of(root, r)
        os.makedirs(d, exist_ok=True)
        for st in r["also"]:
            link = os.path.join(root, "results", st, r["run_id"])
            os.makedirs(os.path.dirname(link), exist_ok=True)
            if not os.path.lexists(link):
                os.symlink(os.path.relpath(d, os.path.dirname(link)), link)


def shard_runs(runs, shard, num_shards):
    """Round-robin within each (stage, generator) group: every shard gets a share of
    every group and loads each generator at most once per stage."""
    out, counters = [], {}
    for r in runs:
        g = (r["stage"], r["cfg"]["generator"])
        i = counters.get(g, 0)
        counters[g] = i + 1
        if (i + hash_shift(g, num_shards)) % num_shards == shard:
            out.append(r)
    return out


def hash_shift(g, n):
    import zlib
    return zlib.crc32("|".join(g).encode()) % n


@contextlib.contextmanager
def redirect_to(path):
    with open(path, "a", buffering=1) as f, contextlib.redirect_stdout(f), contextlib.redirect_stderr(f):
        yield f


def run_plan(root, runs, args):
    from mmmepa.pipeline import RunContext, execute
    ctx = RunContext(root)
    real_out = sys.stdout
    tag = f"gpu{os.environ.get('CUDA_VISIBLE_DEVICES', '?')} " if args.num_shards > 1 else ""
    counts = {"ok": 0, "skipped": 0, "failed": 0}
    failed_path = os.path.join(root, "results", "failed.txt")
    for i, r in enumerate(runs, 1):
        d = run_dir_of(root, r)
        done = os.path.join(d, "DONE")
        t0 = time.time()
        if os.path.exists(done):
            status = "skipped"
        else:
            os.makedirs(d, exist_ok=True)
            try:
                with redirect_to(os.path.join(d, "log.txt")):
                    print(f"=== {time.strftime('%Y-%m-%d %H:%M:%S')} {r['run_id']} (stage {r['stage']})")
                    summ = execute(r["cfg"], d, ctx, batch_size=args.batch_size)
                    print(json.dumps(summ, indent=2))
                with open(done, "w") as f:
                    f.write(time.strftime("%Y-%m-%d %H:%M:%S"))
                status = "ok"
            except Exception as e:
                status = "failed"
                tb = traceback.format_exc()
                with open(os.path.join(d, "log.txt"), "a") as f:
                    f.write(tb)
                with open(failed_path, "a") as f:
                    f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}\t{r['stage']}\t{r['run_id']}\t"
                            f"{type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}\n")
                try:
                    import torch
                    torch.cuda.empty_cache()
                except Exception:
                    pass
        counts[status] += 1
        print(f"[{tag}{i}/{len(runs)}] stage={r['stage']} run_id={r['run_id']} status={status} "
              f"time={fmt_time(time.time() - t0)}", file=real_out, flush=True)
    return counts


def main():
    ap = argparse.ArgumentParser(parents=[single_parser()], description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out_dir", default=None, help="single-run output dir (default results/adhoc/<run_id>)")
    ap.add_argument("--limit", type=int, default=None,
                    help="smoke test: use the --limit prep under $ROOT/_smoke_test")
    ap.add_argument("--batch_size", type=int, default=4, help="generation batch size")
    ap.add_argument("--plan", default=None)
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--prepare_only", action="store_true")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--summary_out", default=None)
    args = ap.parse_args()
    root = C.get_root(args.limit)

    if args.plan:
        runs = read_plan(args.plan)
        if args.dry_run or args.prepare_only:
            per_stage = {}
            for i, r in enumerate(runs, 1):
                per_stage[r["stage"]] = per_stage.get(r["stage"], 0) + 1
                also = f"  (also used by: {','.join(r['also'])})" if r["also"] else ""
                if args.dry_run:
                    print(f"[{i}/{len(runs)}] stage={r['stage']} run_id={r['run_id']}{also}")
            print(f"TOTAL unique runs: {len(runs)}  per stage: {json.dumps(per_stage)}  "
                  f"shared across stages: {sum(1 for r in runs if r['also'])}")
            if args.prepare_only:
                prepare(root, runs)
            return
        mine = shard_runs(runs, args.shard, args.num_shards)
        counts = run_plan(root, mine, args)
        if args.summary_out:
            with open(args.summary_out, "w") as f:
                json.dump(counts, f)
        print(f"shard {args.shard}/{args.num_shards}: {json.dumps(counts)}", flush=True)
        return

    missing = [k for k in ("dataset", "retriever", "generator") if getattr(args, k) is None]
    if missing:
        ap.error(f"single-run mode needs --{', --'.join(missing)}")
    from mmmepa.pipeline import RunContext, execute
    cfg = C.canonical_config(**cfg_from(args))
    rid = C.run_id_of(cfg)
    out = args.out_dir or os.path.join(root, "results", "adhoc", rid)
    out = os.path.realpath(out)
    if not out.startswith(os.path.realpath(C.ROOT) + os.sep):
        sys.exit(f"--out_dir must be under {C.ROOT}")
    summ = execute(cfg, out, RunContext(root), batch_size=args.batch_size)
    with open(os.path.join(out, "DONE"), "w") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S"))
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
