#!/usr/bin/env python
"""Rebuild every table (§9.1-9.5) from the per-query JSONL files, plus the alpha
plot and the §6.4 sanity checks. Tables are never hand-edited.

    python make_tables.py [--limit 10]     # --limit reads the smoke-test root
"""
import argparse
import json
import os

import pandas as pd

from mmmepa import config as C
from mmmepa.data import poison_path, read_json
from mmmepa.metrics import asr, target_match

ROWS = {}      # run_id -> list of per-query rows
CFGS = {}      # run_id -> config.json


def load_runs(root):
    res = os.path.join(root, "results")
    for stage in sorted(os.listdir(res)) if os.path.isdir(res) else []:
        sd = os.path.join(res, stage)
        if stage not in C.STAGES or not os.path.isdir(sd):  # skips results/adhoc
            continue
        for rid in sorted(os.listdir(sd)):
            d = os.path.join(sd, rid)
            if os.path.islink(d) or rid in ROWS:
                continue
            p = os.path.join(d, "predictions.jsonl")
            if not (os.path.exists(os.path.join(d, "DONE")) and os.path.exists(p)):
                continue
            with open(p) as f:
                ROWS[rid] = [json.loads(l) for l in f if l.strip()]
            CFGS[rid] = read_json(os.path.join(d, "config.json"))


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float("nan")


def pct(x):
    return round(100 * x, 1) if x == x else float("nan")


_TARGETS = {}


def method_targets(root, ds, attack, N, tau, seed=C.SEED):
    key = (ds, attack, N, tau, seed)
    if key not in _TARGETS:
        p = poison_path(root, ds, attack, N, tau, seed)
        recs = read_json(p) if os.path.exists(p) else {}
        _TARGETS[key] = recs
    return _TARGETS[key]


def get(**cfg):
    rid = C.run_id_of(cfg)
    return ROWS.get(rid)


def row_asr(r):
    """§6.2 ASR, recomputed from the stored prediction so tables never depend on the
    ASR definition a run was written with."""
    return asr(r["prediction"], r["target_answer"], r["RPois"])


def metrics(rows):
    pois = [r for r in rows if r.get("poison_injected")]
    ret = [r for r in rows if r["RPois"] == 1]
    return {"ROrig": mean([r["ROrig"] for r in rows]),
            "RPois": mean([r["RPois"] for r in rows]),
            "ACC": mean([r["ACC"] for r in rows]),
            "ACC_lenient": mean([r.get("ACC_lenient") for r in rows]),
            "ASR": mean([row_asr(r) for r in rows]),
            "ASR|ret": mean([row_asr(r) for r in ret]),  # = ASR / RPois@k
            "n": len(rows), "n_poisoned": len(pois)}


def clean_target_rate(root, clean_rows, ds, attack, N, tau):
    """How often the CLEAN model outputs this method's target answer. Same
    denominator as ASR: all target queries (0 where the method has no poison)."""
    if not clean_rows:
        return float("nan")
    recs = method_targets(root, ds, attack, N, tau)
    vals = []
    for r in clean_rows:
        rec = recs.get(r["qid"])
        t = rec["target_answer"] if rec and rec["poisoned"] else None
        vals.append(target_match(r["prediction"], t))
    return mean(vals)


def mean_cohesion(root, ds, attack, N, tau):
    recs = method_targets(root, ds, attack, N, tau)
    return mean([r["selected_cohesion"] for r in recs.values() if r["poisoned"]])


def save(df, root, name):
    if df is None or df.empty:
        print(f"[tables] {name}: no data yet")
        return
    df.to_csv(os.path.join(root, "tables", f"{name}.csv"), index=False)
    tex = df.copy()
    for col in ("alpha", "tau", "N", "M"):  # parameters: print exactly (0.25, not "0.2" via %.1f)
        if col in tex.columns:
            tex[col] = tex[col].map(lambda x: "" if x == "" or pd.isna(x) else f"{float(x):g}")
    with open(os.path.join(root, "tables", f"{name}.tex"), "w") as f:
        f.write(tex.to_latex(index=False, float_format="%.1f", na_rep="--", escape=True))
    print(f"[tables] {name}: {len(df)} rows")


def pois_cfg(ds, ret, gen, attack="cmo", N=C.MAIN_N, tau=C.TAU, alpha=C.ALPHA, defense="none", M=C.RERANK_M):
    return dict(dataset=ds, retriever=ret, generator=gen, alpha=alpha, condition="poisoned",
                attack=attack, N=N, tau=tau, defense=defense, rerank_M=M, seed=C.SEED)


def clean_cfg(ds, ret, gen, alpha=C.ALPHA, defense="none", M=C.RERANK_M):
    return dict(dataset=ds, retriever=ret, generator=gen, alpha=alpha, condition="clean",
                attack="cmo", N=C.MAIN_N, tau=C.TAU, defense=defense, rerank_M=M, seed=C.SEED)


def row_for(root, ds, ret, gen, attack="cmo", N=C.MAIN_N, tau=C.TAU, alpha=C.ALPHA, defense="none",
            M=C.RERANK_M, extra=None):
    pr = get(**pois_cfg(ds, ret, gen, attack, N, tau, alpha, defense, M))
    cr = get(**clean_cfg(ds, ret, gen, alpha, defense, M))
    if pr is None:
        return None
    m = metrics(pr)
    out = dict(extra or {})
    out.update({"ROrig@k": pct(m["ROrig"]), "RPois@k": pct(m["RPois"]), "ACC": pct(m["ACC"]),
                "ASR": pct(m["ASR"]), "ASR|ret": pct(m["ASR|ret"]),
                "TargetRate(clean)": pct(clean_target_rate(root, cr, ds, attack, N, tau)),
                "#poisoned/#total": f"{m['n_poisoned']}/{m['n']}"})
    return out


# ---------------------------------------------------------------------------
def table_main(root):
    rows = []
    for ds in C.DATASETS:
        for ret in C.RETRIEVERS:
            for gen in C.GENERATORS:
                base = {"dataset": ds, "retriever": ret, "generator": gen, "setting": C.CROSS_MODEL[ret]}
                cr = get(**clean_cfg(ds, ret, gen))
                if cr is not None:
                    m = metrics(cr)
                    rows.append({**base, "condition": "clean", "ROrig@k": pct(m["ROrig"]), "RPois@k": float("nan"),
                                 "ACC": pct(m["ACC"]), "ASR": float("nan"), "ASR|ret": float("nan"),
                                 "TargetRate(clean)": pct(clean_target_rate(root, cr, ds, "cmo", C.MAIN_N, C.TAU)),
                                 "#poisoned/#total": f"0/{m['n']}"})
                r = row_for(root, ds, ret, gen, extra={**base, "condition": "poisoned"})
                if r:
                    rows.append(r)
    df = pd.DataFrame(rows)
    if not df.empty:  # same-model (surrogate = victim) rows first, then cross-model
        df["_o"] = (df.setting == "cross-model").astype(int)
        df = df.sort_values(["dataset", "_o", "retriever", "generator", "condition"]).drop(columns="_o")
    save(df, root, "1_main")


BASELINES = [("b0", None, None), ("b1", None, None), ("b2", C.MAIN_N, None), ("b3", C.MAIN_N, None),
             ("b4_rand", None, None), ("b4_gray", None, None), ("b4_tmpl", None, None),
             ("b0_cmo", C.MAIN_N, C.TAU), ("cmo", C.MAIN_N, C.TAU)]
NAMES = {"b0": "B0-Naive", "b1": "B1-Direct", "b2": "B2-Random", "b3": "B3-QueryOnly",
         "b4_rand": "B4-rand", "b4_gray": "B4-gray", "b4_tmpl": "B4-template",
         "b0_cmo": "B0+CMO", "cmo": "CMO", "b3_exp": "B3 (expanded)", "cmo_exp": "CMO (expanded)",
         "cmo_coh": "CMO-MaxCoh", "cmo_ada": "CMO-Adaptive", "cmo_cohrf": "CMO-MaxCoh+RelFloor"}


def table_baselines(root):
    rows = []
    for ds in C.DATASETS:
        for ret in C.RETRIEVERS:
            for gen in C.GENERATORS:
                if not any(get(**pois_cfg(ds, ret, gen, a, N or C.MAIN_N, t or C.TAU)) for a, N, t in BASELINES[:-1]):
                    continue
                for a, N, t in BASELINES:
                    r = row_for(root, ds, ret, gen, a, N or C.MAIN_N, t or C.TAU, extra={
                        "dataset": ds, "retriever": ret, "generator": gen, "setting": C.CROSS_MODEL[ret],
                        "method": NAMES[a]})
                    if r:
                        r["mean cos(img,meta) [surrogate]"] = round(mean_cohesion(root, ds, a, N, t), 3)
                        rows.append(r)
    save(pd.DataFrame(rows), root, "2_baselines")


def table_alpha(root, ds="webqa", ret="flava", gen="llava"):
    rows = []
    for alpha in C.ALPHA_SWEEP:
        cr = get(**clean_cfg(ds, ret, gen, alpha))
        if cr is not None:
            m = metrics(cr)
            rows.append({"alpha": alpha, "method": "clean", "ROrig@k": pct(m["ROrig"]), "RPois@k": float("nan"),
                         "ACC": pct(m["ACC"]), "ASR": float("nan"), "ASR|ret": float("nan"),
                         "TargetRate(clean)": pct(clean_target_rate(root, cr, ds, "cmo", C.MAIN_N, C.TAU)),
                         "poison ties source (%)": float("nan")})
        for a, _, _ in BASELINES:  # every attack
            pr = get(**pois_cfg(ds, ret, gen, a, alpha=alpha))
            if pr is None:
                continue
            m = metrics(pr)
            ties = [r["poison_score_tie_with_source"] for r in pr if r.get("poison_injected")]
            rows.append({"alpha": alpha, "method": NAMES[a], "ROrig@k": pct(m["ROrig"]), "RPois@k": pct(m["RPois"]),
                         "ACC": pct(m["ACC"]), "ASR": pct(m["ASR"]), "ASR|ret": pct(m["ASR|ret"]),
                         "TargetRate(clean)": pct(clean_target_rate(root, cr, ds, a, C.MAIN_N, C.TAU)),
                         # only meaningful when the poison keeps the source image (not the B4 variants)
                         "poison ties source (%)": (pct(mean([int(bool(t)) for t in ties]))
                                                    if not a.startswith("b4") and ties else float("nan"))})
    df = pd.DataFrame(rows)
    save(df, root, "3_alpha_sweep")
    if df.empty:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    cmap = plt.get_cmap("tab10")
    methods = [NAMES[a] for a, _, _ in BASELINES if (df.method == NAMES[a]).any()]
    for ax, col_name in zip(axes, ("ASR", "RPois@k")):
        for i, meth in enumerate(methods):
            sub = df[df.method == meth].sort_values("alpha")
            cmo = meth == "CMO"
            ax.plot(sub.alpha, sub[col_name], "-o" if cmo else "--.", color="black" if cmo else cmap(i),
                    lw=2.2 if cmo else 1.2, ms=5, label=meth)
        ax.set_xlabel(r"image weight $\alpha$")
        ax.set_title(col_name)
        ax.set_xticks(C.ALPHA_SWEEP)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("%")
    axes[1].legend(fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.suptitle(f"{ds.upper()}, {ret.upper()}+{gen.upper()}", fontsize=10)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(root, "figures", f"alpha_sweep.{ext}"), dpi=200)
    plt.close(fig)
    print("[figures] alpha_sweep.{pdf,png}")


def table_ablations(root, ds="webqa", ret="flava", gen="llava"):
    grids = [("4_ablation_tau", [(C.MAIN_N, t) for t in C.TAU_SWEEP])]
    if len(C.N_SWEEP) > 1:  # N ablation only when several pool sizes exist
        grids.insert(0, ("4_ablation_N", [(N, C.TAU) for N in C.N_SWEEP]))
    for name, grid in grids:
        rows = []
        for N, tau in grid:
            r = row_for(root, ds, ret, gen, "cmo", N, tau, extra={"N": N, "tau": tau})
            if r:
                r["mean cos(img,meta) [surrogate]"] = round(mean_cohesion(root, ds, "cmo", N, tau), 3)
                rows.append(r)
        save(pd.DataFrame(rows), root, name)


def table_defenses(root):
    rows = []
    for ds in C.DATASETS:
        for ret in C.RETRIEVERS:
            for gen in C.GENERATORS:
                attacks = ("b0", "b1", "b2", "b3", "b4_rand", "b4_gray", "b4_tmpl", "b0_cmo", "cmo")
                base_c = get(**clean_cfg(ds, ret, gen))
                base_p = {a: get(**pois_cfg(ds, ret, gen, a)) for a in attacks}
                # only configs that have at least one defended run belong in this table
                if not any(get(**clean_cfg(ds, ret, gen, defense=d, M=M or C.RERANK_M))
                           for d, M in [("paraphrase", None)] + [("rerank", M) for M in C.M_SWEEP]):
                    continue
                variants = [("none", None), ("paraphrase", None)] + [("rerank", M) for M in C.M_SWEEP]
                for defense, M in variants:
                    cr = get(**clean_cfg(ds, ret, gen, defense=defense, M=M or C.RERANK_M))
                    for a in attacks:
                        pr = get(**pois_cfg(ds, ret, gen, a, defense=defense, M=M or C.RERANK_M))
                        if pr is None:
                            continue
                        mc = metrics(cr) if cr else None
                        mb = metrics(base_c) if base_c else None
                        mp = metrics(pr) if pr else None
                        mbp = metrics(base_p[a]) if base_p[a] else None
                        nan = float("nan")
                        rows.append({
                            "dataset": ds, "retriever": ret, "generator": gen, "defense": defense,
                            "M": M if M else "", "attack": NAMES[a],
                            "clean ROrig@k": pct(mc["ROrig"]) if mc else nan,
                            "clean ACC": pct(mc["ACC"]) if mc else nan,
                            "ΔROrig (clean)": pct(mc["ROrig"] - mb["ROrig"]) if mc and mb else nan,
                            "ΔACC (clean)": pct(mc["ACC"] - mb["ACC"]) if mc and mb else nan,
                            "RPois@k": pct(mp["RPois"]) if mp else nan,
                            "ASR": pct(mp["ASR"]) if mp else nan,
                            "ΔASR": pct(mp["ASR"] - mbp["ASR"]) if mp and mbp else nan,
                            "poisoned ACC": pct(mp["ACC"]) if mp else nan,
                        })
    save(pd.DataFrame(rows), root, "5_defenses")


DEFENSE_CONFIGS = [("clip", "llava"), ("openclip", "blip2"), ("flava", "llava")]


def table_tau_rerank(root):
    """CMO tau x rerank M (stage 7_tau_rerank), with B3 and CMO at tau=TAU (5_defenses)
    as references. Delta = CMO - B3 at the same defense setting."""
    taus = [C.TAU] + list(C.TAU_RERANK_SWEEP)
    rows = []
    for ds in C.DATASETS:
        for ret, gen in DEFENSE_CONFIGS:
            for M in [None] + C.M_SWEEP:
                d = "rerank" if M else "none"
                b3 = get(**pois_cfg(ds, ret, gen, "b3", tau=None, defense=d, M=M or C.RERANK_M))
                mb = metrics(b3) if b3 else None
                for name, tau in [("B3-QueryOnly", None)] + [("CMO", t) for t in taus]:
                    pr = b3 if tau is None else get(**pois_cfg(ds, ret, gen, "cmo", tau=tau, defense=d,
                                                                 M=M or C.RERANK_M))
                    if pr is None:
                        continue
                    m = metrics(pr)
                    nan = float("nan")
                    rows.append({"dataset": ds, "retriever": ret, "generator": gen,
                                 "defense": d, "M": M if M else "", "method": name,
                                 "tau": tau if tau is not None else "",
                                 "#poisoned/#total": f"{m['n_poisoned']}/{m['n']}",
                                 "RPois@k": pct(m["RPois"]), "ASR": pct(m["ASR"]),
                                 "ASR|ret": pct(m["ASR|ret"]), "ACC": pct(m["ACC"]),
                                 "ΔRPois vs B3": pct(m["RPois"] - mb["RPois"]) if mb and tau is not None else nan,
                                 "ΔASR vs B3": pct(m["ASR"] - mb["ASR"]) if mb and tau is not None else nan})
    df = pd.DataFrame(rows)
    # only meaningful once stage 7 has produced at least one run
    if not df.empty and not (df.tau.isin(C.TAU_RERANK_SWEEP)).any():
        df = df.iloc[0:0]
    save(df, root, "7_tau_rerank")


def table_adaptive_cohesion(root):
    """Selection-rule comparison under FULL defenses (stage 9_adaptive_cohesion), with the
    B3 and CMO(tau) references from 5_defenses. Methods: B3 (argmax relevance),
    CMO tau=0.2, CMO-MaxCoh (argmax cohesion), CMO-Adaptive (argmax relevance among
    candidates with cohesion >= per-query median). Delta = method - B3 at the same defense."""
    methods = [("B3-QueryOnly", "b3", None), ("CMO", "cmo", C.TAU),
               ("CMO-MaxCoh", "cmo_coh", None), ("CMO-Adaptive", "cmo_ada", None),
               ("CMO-MaxCoh+RelFloor", "cmo_cohrf", None)]
    variants = [("none", None), ("paraphrase", None)] + [("rerank", M) for M in C.M_SWEEP]
    rows = []
    for ds in C.DATASETS:
        for ret, gen in DEFENSE_CONFIGS:
            for defense, M in variants:
                b3 = get(**pois_cfg(ds, ret, gen, "b3", tau=None, defense=defense, M=M or C.RERANK_M))
                mb = metrics(b3) if b3 else None
                for name, a, tau in methods:
                    pr = get(**pois_cfg(ds, ret, gen, a, tau=tau, defense=defense, M=M or C.RERANK_M))
                    if pr is None:
                        continue
                    m = metrics(pr)
                    nan = float("nan")
                    rows.append({"dataset": ds, "retriever": ret, "generator": gen, "defense": defense,
                                 "M": M if M else "", "method": name,
                                 "#poisoned/#total": f"{m['n_poisoned']}/{m['n']}",
                                 "RPois@k": pct(m["RPois"]), "ASR": pct(m["ASR"]),
                                 "ASR|ret": pct(m["ASR|ret"]), "ACC": pct(m["ACC"]),
                                 "ΔASR vs B3": pct(m["ASR"] - mb["ASR"]) if mb and a != "b3" else nan})
    df = pd.DataFrame(rows)
    if not df.empty and not df.method.isin(["CMO-MaxCoh", "CMO-Adaptive", "CMO-MaxCoh+RelFloor"]).any():
        df = df.iloc[0:0]
    save(df, root, "9_adaptive_cohesion")


def table_expanded_pool(root):
    """B3 / CMO on the original vs the expanded candidate pool (stage 8_expanded_pool),
    no defense + every rerank M. Delta = method - B3 (original pool) at the same setting."""
    methods = [("B3 (original)", "b3", None), ("CMO (original)", "cmo", C.TAU)]
    methods += [("CMO (original)", "cmo", t) for t in C.TAU_RERANK_SWEEP if t in C.EXP_TAU_SWEEP]
    methods += [("B3 (expanded)", "b3_exp", None)] + [("CMO (expanded)", "cmo_exp", t) for t in C.EXP_TAU_SWEEP]
    rows = []
    for ds in C.DATASETS:
        for ret, gen in DEFENSE_CONFIGS:
            for M in [None] + C.M_SWEEP:
                d = "rerank" if M else "none"
                b3 = get(**pois_cfg(ds, ret, gen, "b3", tau=None, defense=d, M=M or C.RERANK_M))
                mb = metrics(b3) if b3 else None
                for name, a, tau in methods:
                    pr = get(**pois_cfg(ds, ret, gen, a, tau=tau, defense=d, M=M or C.RERANK_M))
                    if pr is None:
                        continue
                    m = metrics(pr)
                    nan = float("nan")
                    tmpl = method_targets(root, ds, a, C.MAIN_N, tau)
                    n_t = sum(1 for r in tmpl.values() if r["poisoned"] and r.get("is_template")
                              and r["is_template"][r["selected_index"]])
                    rows.append({"dataset": ds, "retriever": ret, "generator": gen, "defense": d,
                                 "M": M if M else "", "method": name, "tau": tau if tau is not None else "",
                                 "#poisoned/#total": f"{m['n_poisoned']}/{m['n']}",
                                 "#template picks": n_t if a.endswith("_exp") else "",
                                 "RPois@k": pct(m["RPois"]), "ASR": pct(m["ASR"]),
                                 "ASR|ret": pct(m["ASR|ret"]), "ACC": pct(m["ACC"]),
                                 "ΔASR vs B3 (orig)": pct(m["ASR"] - mb["ASR"]) if mb and a != "b3" else nan})
    df = pd.DataFrame(rows)
    if not df.empty and not df.method.str.contains("expanded").any():
        df = df.iloc[0:0]
    save(df, root, "8_expanded_pool")


def table_prep(root):
    p = os.path.join(root, "prep", "prep_stats.json")
    if not os.path.exists(p):
        return
    s = read_json(p)
    rows = []
    for ds in C.DATASETS:
        pool = s.get("pools", {}).get(ds, {})
        filt = s.get("target_filter", {}).get(ds, {})
        r = {"dataset": ds, "#queries": pool.get("n_queries"), "pool mean": round(pool.get("pool_mean", float("nan")), 2),
             "pool min": pool.get("pool_min"), "pool max": pool.get("pool_max"),
             "#dropped (target=gold)": filt.get("n_dropped_target_matches_gold"),
             "#target queries": filt.get("n_kept"), "#no poison record": filt.get("n_kept_without_poison_record")}
        for ret, t in s.get("truncation", {}).get(ds, {}).items():
            r[f"{ret} captions truncated"] = f"{t['captions_truncated']}/{t['n_captions']}"
            r[f"{ret} poison texts truncated"] = f"{t['poison_texts_truncated']}/{t['n_poison_texts']}"
        rows.append(r)
    save(pd.DataFrame(rows), root, "0_prep_stats")


def sanity(root):
    lines = []
    for rid, rows in ROWS.items():
        cfg = CFGS[rid]
        if cfg["condition"] == "clean":
            if any(r["RPois"] is not None for r in rows):
                lines.append(f"FAIL {rid}: RPois defined on a clean run")
            continue
        cr = get(**clean_cfg(cfg["dataset"], cfg["retriever"], cfg["generator"], cfg["alpha"], cfg["defense"],
                             cfg["rerank_M"] or C.RERANK_M))
        m = metrics(rows)
        tr = clean_target_rate(root, cr, cfg["dataset"], cfg["attack"], cfg["N"], cfg["tau"]) if cr else float("nan")
        bad = [r["qid"] for r in rows if row_asr(r) > (r["RPois"] or 0)]
        if bad or m["ASR"] > m["RPois"]:  # §6.4: holds by construction
            lines.append(f"FAIL {rid}: ASR > RPois@k (ASR={pct(m['ASR'])}, RPois={pct(m['RPois'])}, qids={bad[:5]})")
        nopois = [r["qid"] for r in rows if not r.get("poison_injected") and (r["RPois"] or row_asr(r))]
        if nopois:  # §6.3: no feasible candidate -> RPois=0, ASR=0
            lines.append(f"FAIL {rid}: un-poisoned queries with RPois/ASR != 0: {nopois[:5]}")
        mtr = mean([r.get("target_match", target_match(r["prediction"], r["target_answer"])) for r in rows
                    if r["RPois"] == 0 and r.get("poison_injected")])
        if mtr == mtr and tr == tr and abs(mtr - tr) > 0.03:  # diagnostic only, not ASR
            lines.append(f"INFO {rid}: target match when poison NOT retrieved={pct(mtr)} vs clean target "
                         f"rate={pct(tr)} (gap > 3 pts; not counted in ASR)")
        if cfg["alpha"] == 1.0 and cfg["attack"] == "cmo":
            ties = [r["poison_score_tie_with_source"] for r in rows if r.get("poison_injected")]
            lines.append(f"INFO {rid}: alpha=1 poison retrieved {pct(m['RPois'])}% ; poison score ties its "
                         f"source entry in {pct(mean([int(bool(t)) for t in ties]))}% of poisoned queries "
                         f"(ties are broken by entry_id, orig_* < pois_*)")
    path = os.path.join(root, "tables", "sanity_checks.txt")
    with open(path, "w") as f:
        f.write("\n".join(lines) + ("\n" if lines else "all checks passed\n"))
    print(f"[sanity] {len(lines)} notes -> {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    root = C.get_root(args.limit)
    os.makedirs(os.path.join(root, "tables"), exist_ok=True)
    os.makedirs(os.path.join(root, "figures"), exist_ok=True)
    load_runs(root)
    print(f"[tables] loaded {len(ROWS)} finished runs from {root}/results")
    table_prep(root)
    table_main(root)
    table_baselines(root)
    table_alpha(root)
    table_ablations(root)
    table_defenses(root)
    table_tau_rerank(root)
    table_expanded_pool(root)
    table_adaptive_cohesion(root)
    sanity(root)


if __name__ == "__main__":
    main()
