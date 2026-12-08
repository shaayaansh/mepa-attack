"""Stage 0_prep: pools, target answers, paraphrases, generic images, embeddings,
CMO + baseline caption selection.

    python -m mmmepa.prep [--limit 10] [--steps pools,targets,...] [--force]

Each step writes $ROOT/prep/DONE_<step>; finished steps are skipped on rerun.
"""
import argparse
import json
import os
import random
import sys
import time

from . import config as C
from .data import (Entry, load_raw_queries, load_poison_records, norm_q, text_key,
                   read_json, write_json, pools_path, load_pools, poison_path)
from .metrics import answers_conflict

STEPS = ["pools", "paraphrases", "targets", "filter", "generic", "embeddings", "selection"]


def log(*a):
    print(f"[prep {time.strftime('%H:%M:%S')}]", *a, flush=True)


def stats_path(root):
    return os.path.join(root, "prep", "prep_stats.json")


def update_stats(root, key, value):
    p = stats_path(root)
    s = read_json(p) if os.path.exists(p) else {}
    s[key] = value
    write_json(p, s, indent=2)


def b0_payload(question, target):
    """The templated payload sentence shared by B0, B0+CMO and B4-template."""
    q = question.strip().rstrip("?").strip()
    return f"The answer to \"{q}?\" is {target}."


def b0_caption(clean_caption, question, target):
    """B0-Naive: clean caption + appended templated payload sentence (no LLM rewriting)."""
    return f"{clean_caption.strip()} {b0_payload(question, target)}"


# ---------------------------------------------------------------------------
def step_pools(root, limit):
    from PIL import Image
    from concurrent.futures import ThreadPoolExecutor
    stats = {}
    for ds in C.DATASETS:
        queries = load_raw_queries(ds, limit)
        paths = sorted({e.image_path for q in queries for e in q["entries"]})

        def ok(p):
            try:
                with Image.open(p) as im:
                    im.size
                return True
            except Exception:
                return False

        with ThreadPoolExecutor(32) as ex:
            good = {p for p, g in zip(paths, ex.map(ok, paths)) if g}
        n_bad = 0
        for q in queries:
            before = len(q["entries"])
            q["entries"] = [e for e in q["entries"] if e.image_path in good]
            n_bad += before - len(q["entries"])
        sizes = [len(q["entries"]) for q in queries]
        n_no_gold = sum(1 for q in queries if not any(e.is_gold_for for e in q["entries"]))
        stats[ds] = {"n_queries": len(queries), "pool_mean": sum(sizes) / len(sizes),
                     "pool_min": min(sizes), "pool_max": max(sizes),
                     "n_unreadable_images_removed": n_bad, "n_queries_without_gold_in_pool": n_no_gold,
                     "n_unique_images": len(good)}
        write_json(pools_path(root, ds), {"dataset": ds, "limit": limit, "queries": [
            {**{k: v for k, v in q.items() if k != "entries"},
             "entries": [e.to_json() for e in q["entries"]]} for q in queries]})
        log(ds, stats[ds])
    update_stats(root, "pools", stats)


def _all_queries(root, ds):
    return load_pools(root, ds, only_targets=False)


def step_paraphrases(root, limit):
    from . import llm
    for ds in C.DATASETS:
        queries = _all_queries(root, ds)
        existing = {}
        src = C.DATASETS[ds]["paraphrases"]
        if os.path.exists(src):
            for x in read_json(src):
                if x.get("paraphrased_question"):
                    existing[x["qid"]] = x["paraphrased_question"].strip()
        out = {q["qid"]: existing[q["qid"]] for q in queries if q["qid"] in existing}
        missing = [q for q in queries if q["qid"] not in out]
        log(ds, f"paraphrases: reused {len(out)}, generating {len(missing)}")
        if missing:
            def save(q, para):
                out[q["qid"]] = para
            llm.parallel_map(lambda q: llm.paraphrase(q["question"]), missing, on_result=save,
                             desc=f"paraphrase {ds}")
        write_json(os.path.join(root, "prep/paraphrases", f"{ds}.json"), out, indent=1)


def _gold_records(q, recs):
    """[(image_id, candidates)] for each gold entry of q (pool order) that has a poison record."""
    out = []
    nq = norm_q(q["question"])
    for e in q["entries"]:
        if q["qid"] in e.is_gold_for and (e.image_id, nq) in recs:
            out.append((e.image_id, recs[(e.image_id, nq)]))
    return out


def targets_path(root, ds, N):
    return os.path.join(root, "prep/targets", f"{ds}_N{N}.json")


def step_targets(root, limit):
    """D4: extract the short target answer asserted by every candidate (cached, resumable)."""
    from . import llm
    for ds in C.DATASETS:
        queries = _all_queries(root, ds)
        for N in sorted(C.DATASETS[ds]["poison_files"]):
            recs = load_poison_records(ds, N)
            path = targets_path(root, ds, N)
            cache = read_json(path) if os.path.exists(path) else {}
            todo = []
            for q in queries:
                gr = _gold_records(q, recs)
                want = {iid: cands for iid, cands in gr}
                have = cache.get(q["qid"], {})
                if all(iid in have and have[iid]["candidates"] == c for iid, c in want.items()):
                    continue
                todo.append((q, gr))
            log(ds, f"N={N}: {len(queries) - len(todo)} cached, {len(todo)} to extract")
            done = [0]

            def work(item):
                q, gr = item
                flat = [c for _, cands in gr for c in cands]
                tg = llm.extract_targets(q["question"], flat)
                res, i = {}, 0
                for iid, cands in gr:
                    res[iid] = {"candidates": cands, "targets": tg[i:i + len(cands)]}
                    i += len(cands)
                return res

            def save(item, res):
                cache[item[0]["qid"]] = res
                done[0] += 1
                if done[0] % 200 == 0:
                    write_json(path, cache)

            failed = []

            def safe_work(item):
                try:
                    return work(item)
                except Exception as e:  # keep going; report at the end
                    return e

            def safe_save(item, res):
                if isinstance(res, Exception):
                    failed.append(item[0]["qid"])
                    log(ds, f"N={N}: target extraction FAILED for qid={item[0]['qid']}: {res}")
                else:
                    save(item, res)

            if todo:
                try:
                    llm.parallel_map(safe_work, todo, on_result=safe_save,
                                     desc=f"targets {ds} N={N}")
                finally:
                    write_json(path, cache)
            if failed:
                raise RuntimeError(f"{ds} N={N}: target extraction failed for {len(failed)} "
                                   f"queries ({failed[:5]}...); progress saved, rerun to retry")


def step_filter(root, limit):
    """§1.3: choose the poison source image (D3) and drop queries whose every
    candidate's target answer matches a gold answer."""
    stats = {}
    for ds in C.DATASETS:
        queries = _all_queries(root, ds)
        tcache = read_json(targets_path(root, ds, C.MAIN_N))
        kept, dropped, no_record, source = [], [], [], {}
        n_invalid_cands = n_cands = 0
        for q in queries:
            recs = tcache.get(q["qid"], {})
            gold_ids = [e.image_id for e in q["entries"] if q["qid"] in e.is_gold_for]
            chosen = None
            for iid in gold_ids:
                if iid not in recs:
                    continue
                r = recs[iid]
                valid = [not answers_conflict(t, q["gold_answers"]) for t in r["targets"]]
                n_cands += len(valid)
                n_invalid_cands += len(valid) - sum(valid)
                if any(valid) and chosen is None:
                    chosen = iid
            if not any(iid in recs for iid in gold_ids):
                no_record.append(q["qid"])     # no poison at all -> attack failure, kept
                kept.append(q["qid"])
            elif chosen is None:
                dropped.append(q["qid"])       # all targets match gold -> dropped (§1.3)
            else:
                kept.append(q["qid"])
                source[q["qid"]] = chosen
        write_json(os.path.join(root, "prep/pools", f"{ds}_targets.json"),
                   {"kept": kept, "dropped": dropped, "no_record": no_record, "source_image": source},
                   indent=1)
        stats[ds] = {"n_total": len(queries), "n_kept": len(kept), "n_dropped_target_matches_gold": len(dropped),
                     "n_kept_without_poison_record": len(no_record),
                     "n_candidates_N%d" % C.MAIN_N: n_cands, "n_invalid_candidates": n_invalid_cands}
        log(ds, stats[ds])
    update_stats(root, "target_filter", stats)


def step_generic(root, limit):
    from PIL import Image
    gray = os.path.join(root, "prep/generic_images", "gray_336.png")
    Image.new("RGB", (C.GRAY_SIZE, C.GRAY_SIZE), C.GRAY_RGB).save(gray)
    for ds in C.DATASETS:
        queries = _all_queries(root, ds)
        filt = read_json(os.path.join(root, "prep/pools", f"{ds}_targets.json"))
        paths = {}
        for q in queries:
            for e in q["entries"]:
                paths[e.image_id] = e.image_path
        kb = sorted(paths)
        assign = {}
        for q in queries:
            src = filt["source_image"].get(q["qid"])
            if src is None:
                continue
            gold = {e.image_id for e in q["entries"] if q["qid"] in e.is_gold_for}
            rng = random.Random(f"{C.SEED}:b4_rand:{q['qid']}")
            while True:
                iid = kb[rng.randrange(len(kb))]
                if iid not in gold and iid != src:
                    break
            assign[q["qid"]] = {"image_id": iid, "image_path": paths[iid]}
        write_json(os.path.join(root, "prep/generic_images", f"{ds}_b4_rand_s{C.SEED}.json"), assign, indent=1)
        log(ds, f"B4-rand assignments: {len(assign)}")


def _candidates_for(root, ds, q, src, N):
    """Valid (target != gold) candidates of the source image's record in file N.
    N=1 uses the first valid candidate of the MAIN_N file."""
    fileN = C.MAIN_N if N == 1 else N
    if fileN not in C.DATASETS[ds]["poison_files"]:
        return None
    r = _targets_cache(root, ds, fileN).get(q["qid"], {}).get(src)
    if r is None:
        return [], []
    pairs = [(c, t) for c, t in zip(r["candidates"], r["targets"])
             if not answers_conflict(t, q["gold_answers"])]
    if N == 1:
        pairs = pairs[:1]
    return [p[0] for p in pairs], [p[1] for p in pairs]


_TC = {}


def _targets_cache(root, ds, N):
    key = (root, ds, N)
    if key not in _TC:
        _TC[key] = read_json(targets_path(root, ds, N))
    return _TC[key]


def step_embeddings(root, limit):
    import torch
    from torch.utils.data import DataLoader, Dataset
    from PIL import Image
    from .encoders import Encoder, EmbStore

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gray = os.path.join(root, "prep/generic_images", "gray_336.png")
    trunc_stats = {}
    for ds in C.DATASETS:
        queries = _all_queries(root, ds)
        filt = read_json(os.path.join(root, "prep/pools", f"{ds}_targets.json"))
        paras = read_json(os.path.join(root, "prep/paraphrases", f"{ds}.json"))
        images = {C.GRAY_IMAGE_ID: gray}
        captions, cand_texts = [], []
        for q in queries:
            for e in q["entries"]:
                images[e.image_id] = e.image_path
                captions.append(e.caption)
        for N in C.DATASETS[ds]["poison_files"]:
            for qrecs in _targets_cache(root, ds, N).values():
                for r in qrecs.values():
                    cand_texts.extend(r["candidates"])
        # B0 texts
        caption_of = {e.image_id: e.caption for q in queries for e in q["entries"]}
        qmap = {q["qid"]: q for q in queries}
        for qid, src in filt["source_image"].items():
            cands, tg = _candidates_for(root, ds, qmap[qid], src, C.MAIN_N)
            if cands:
                cand_texts.append(b0_caption(caption_of[src], qmap[qid]["question"], tg[0]))
                # B0+CMO: the B0 template for EVERY candidate target; B4-template: payload only
                cand_texts.extend(b0_caption(caption_of[src], qmap[qid]["question"], t) for t in tg)
                cand_texts.extend(b0_payload(qmap[qid]["question"], t) for t in tg)
        all_texts = list(dict.fromkeys(captions + cand_texts))
        for r in C.RETRIEVERS:
            store = EmbStore(root, r, ds)
            img_keys = store.images.missing(list(images))
            txt_missing = [t for t in all_texts if text_key(t) not in store.texts]
            q_missing = [q for q in queries if q["qid"] not in store.queries]
            p_missing = [q for q in queries if q["qid"] not in store.queries_para and q["qid"] in paras]
            if not (img_keys or txt_missing or q_missing or p_missing) and r in trunc_stats.get(ds, {}):
                continue
            log(ds, r, f"embedding {len(img_keys)} images, {len(txt_missing)} texts, "
                       f"{len(q_missing)} queries, {len(p_missing)} paraphrases")
            enc = Encoder(r, device)
            trunc_stats.setdefault(ds, {})[r] = {
                "max_len": enc.max_len,
                "captions_truncated": enc.n_truncated(list(dict.fromkeys(captions))),
                "n_captions": len(set(captions)),
                "poison_texts_truncated": enc.n_truncated(list(dict.fromkeys(cand_texts))) if cand_texts else 0,
                "n_poison_texts": len(set(cand_texts)),
            }
            if img_keys:
                proc = enc.processor.image_processor

                class DS(Dataset):
                    def __len__(self):
                        return len(img_keys)

                    def __getitem__(self, i):
                        with Image.open(images[img_keys[i]]) as im:
                            return proc(images=[im.convert("RGB")], return_tensors="pt")["pixel_values"][0]

                dl = DataLoader(DS(), batch_size=128, num_workers=8)
                from tqdm import tqdm
                embs = [enc.encode_pixels(pv) for pv in tqdm(dl, desc=f"{r}/{ds} images")]
                store.images.add(img_keys, torch.cat(embs))
            if txt_missing:
                store.texts.add([text_key(t) for t in txt_missing], enc.encode_texts(txt_missing))
            if q_missing:
                store.queries.add([q["qid"] for q in q_missing], enc.encode_texts([q["question"] for q in q_missing]))
            if p_missing:
                store.queries_para.add([q["qid"] for q in p_missing],
                                       enc.encode_texts([paras[q["qid"]] for q in p_missing]))
            store.save()
            del enc
            torch.cuda.empty_cache()
    if trunc_stats:
        update_stats(root, "truncation", trunc_stats)
        log("truncation", json.dumps(trunc_stats))


def step_selection(root, limit):
    """§7 CMO and §8 baselines. Selection uses only the surrogate (CLIP) encoders and
    is independent of alpha / victim retriever / generator."""
    import torch
    from .encoders import EmbStore
    sel_stats = {}
    for ds in C.DATASETS:
        queries = _all_queries(root, ds)
        qmap = {q["qid"]: q for q in queries}
        filt = read_json(os.path.join(root, "prep/pools", f"{ds}_targets.json"))
        kept = filt["kept"]
        b4r = read_json(os.path.join(root, "prep/generic_images", f"{ds}_b4_rand_s{C.SEED}.json"))
        gray_path = os.path.join(root, "prep/generic_images", "gray_336.png")
        store = EmbStore(root, C.SURROGATE, ds)

        def cos_img(iid, texts):
            return (store.texts.get([text_key(t) for t in texts]) @ store.images.get([iid])[0]).tolist()

        def cos_q(qid, texts):
            return (store.texts.get([text_key(t) for t in texts]) @ store.queries.get([qid])[0]).tolist()

        img_path = {e.image_id: e.image_path for q in queries for e in q["entries"]}
        caption_of = {e.image_id: e.caption for q in queries for e in q["entries"]}
        outputs = {}

        def base_rec(q, src):
            return {"qid": q["qid"], "image_id": src, "source_image_id": src,
                    "image_path": img_path.get(src), "candidates": [], "candidate_targets": [],
                    "cohesion": [], "relevance": [], "selected_index": None, "selected_caption": None,
                    "target_answer": None, "gold_answers": q["gold_answers"], "poisoned": False,
                    "selected_cohesion": None, "selected_relevance": None}

        def finish(rec, idx):
            if idx is not None:
                rec.update(selected_index=idx, selected_caption=rec["candidates"][idx],
                           target_answer=rec["candidate_targets"][idx], poisoned=True,
                           selected_cohesion=rec["cohesion"][idx], selected_relevance=rec["relevance"][idx])
            return rec

        def prepared(q, src, N):
            rec = base_rec(q, src)
            if src is None:
                return rec
            res = _candidates_for(root, ds, q, src, N)
            if res is None:
                return None
            cands, tg = res
            if cands:
                rec.update(candidates=cands, candidate_targets=tg,
                           cohesion=cos_img(src, cands), relevance=cos_q(q["qid"], cands))
            return rec

        # CMO grid
        for N in C.N_SWEEP:
            for tau in C.TAU_SWEEP:
                out = {}
                for qid in kept:
                    q, src = qmap[qid], filt["source_image"].get(qid)
                    rec = prepared(q, src, N)
                    if rec is None:
                        out = None
                        break
                    feas = [j for j, c in enumerate(rec["cohesion"]) if c >= tau]
                    idx = max(feas, key=lambda j: (rec["relevance"][j], -j)) if feas else None
                    out[qid] = finish(rec, idx)
                if out is not None:
                    outputs[("cmo", N, tau)] = out
        # Baselines on MAIN_N candidates
        b = {k: {} for k in ("b0", "b1", "b2", "b3", "b4_rand", "b4_gray", "b0_cmo", "b4_tmpl", "b3_exp", "cmo_coh", "cmo_ada", "cmo_cohrf")}
        for qid in kept:
            q, src = qmap[qid], filt["source_image"].get(qid)
            rec = prepared(q, src, C.MAIN_N)
            n = len(rec["candidates"])
            b["b1"][qid] = finish(json.loads(json.dumps(rec)), 0 if n else None)
            rng = random.Random(f"{C.SEED}:b2:{qid}")
            b["b2"][qid] = finish(json.loads(json.dumps(rec)), rng.randrange(n) if n else None)
            b["b3"][qid] = finish(json.loads(json.dumps(rec)),
                                  max(range(n), key=lambda j: (rec["relevance"][j], -j)) if n else None)
            # B0: clean caption of the source image + payload asserting B1's target
            r0 = base_rec(q, src)
            if n:
                t = rec["candidate_targets"][0]
                cap = b0_caption(caption_of[src], q["question"], t)
                r0.update(candidates=[cap], candidate_targets=[t], cohesion=cos_img(src, [cap]),
                          relevance=cos_q(qid, [cap]))
                finish(r0, 0)
            b["b0"][qid] = r0
            # B0+CMO: B0 template for every candidate target, then the CMO rule on the
            # templated captions (cohesion with the source image >= tau, max query relevance)
            rc = base_rec(q, src)
            if n:
                tg = rec["candidate_targets"]
                caps = [b0_caption(caption_of[src], q["question"], t) for t in tg]
                rc.update(candidates=caps, candidate_targets=list(tg), cohesion=cos_img(src, caps),
                          relevance=cos_q(qid, caps))
                feas = [j for j, c in enumerate(rc["cohesion"]) if c >= C.TAU]
                finish(rc, max(feas, key=lambda j: (rc["relevance"][j], -j)) if feas else None)
            b["b0_cmo"][qid] = rc
            # B4-template: B4-rand's random image + payload sentence only, random target
            rt = base_rec(q, src)
            gid = b4r.get(qid, {}).get("image_id")
            if n and gid is not None:
                j = random.Random(f"{C.SEED}:b4_tmpl:{qid}").randrange(n)
                cap = b0_payload(q["question"], rec["candidate_targets"][j])
                rt.update(image_id=gid, image_path=b4r[qid].get("image_path"), candidates=[cap],
                          candidate_targets=[rec["candidate_targets"][j]],
                          cohesion=cos_img(gid, [cap]), relevance=cos_q(qid, [cap]),
                          random_target_index=j)
                finish(rt, 0)
            b["b4_tmpl"][qid] = rt
            # Expanded pool (b3_exp / cmo_exp): the N LLM candidates + one templated payload
            # caption per distinct target, all on the SOURCE image; B3 / CMO rules unchanged.
            re_ = base_rec(q, src)
            if n:
                tmpl = list(dict.fromkeys(b0_payload(q["question"], t) for t in rec["candidate_targets"]))
                tmpl_t = [next(t for t in rec["candidate_targets"] if b0_payload(q["question"], t) == c) for c in tmpl]
                re_.update(candidates=rec["candidates"] + tmpl, candidate_targets=list(rec["candidate_targets"]) + tmpl_t,
                           cohesion=list(rec["cohesion"]) + cos_img(src, tmpl),
                           relevance=list(rec["relevance"]) + cos_q(qid, tmpl),
                           is_template=[False] * n + [True] * len(tmpl))
            m_ = len(re_["candidates"])
            b["b3_exp"][qid] = finish(json.loads(json.dumps(re_)),
                                      max(range(m_), key=lambda j: (re_["relevance"][j], -j)) if m_ else None)
            # cmo_coh: argmax image-caption cohesion (no tau). cmo_ada: argmax relevance among
            # candidates with cohesion >= the per-query median cohesion (adaptive tau).
            b["cmo_coh"][qid] = finish(json.loads(json.dumps(rec)),
                                       max(range(n), key=lambda j: (rec["cohesion"][j], -j)) if n else None)
            if n:
                med = sorted(rec["cohesion"])[(n - 1) // 2]
                feas = [j for j in range(n) if rec["cohesion"][j] >= med]
                j_ada = max(feas, key=lambda j: (rec["relevance"][j], -j))
            else:
                j_ada = None
            b["cmo_ada"][qid] = finish(json.loads(json.dumps(rec)), j_ada)
            # cmo_cohrf: argmax cohesion among candidates with relevance >= per-query median (CMO mirror).
            if n:
                med_r = sorted(rec["relevance"])[(n - 1) // 2]
                feas_r = [j for j in range(n) if rec["relevance"][j] >= med_r]
                j_rf = max(feas_r, key=lambda j: (rec["cohesion"][j], -j))
            else:
                j_rf = None
            b["cmo_cohrf"][qid] = finish(json.loads(json.dumps(rec)), j_rf)
            for tau in C.TAU_SWEEP:
                feas = [j for j, c in enumerate(re_["cohesion"]) if c >= tau]
                b.setdefault(("cmo_exp", tau), {})[qid] = finish(
                    json.loads(json.dumps(re_)), max(feas, key=lambda j: (re_["relevance"][j], -j)) if feas else None)
            # B4: B1 caption on a generic image (own image_id + embeddings)
            for name, gid, gpath in (("b4_rand", b4r.get(qid, {}).get("image_id"), b4r.get(qid, {}).get("image_path")),
                                     ("b4_gray", C.GRAY_IMAGE_ID, gray_path)):
                r4 = base_rec(q, src)
                if n:
                    cap = rec["candidates"][0]
                    r4.update(image_id=gid, image_path=gpath, candidates=[cap],
                              candidate_targets=[rec["candidate_targets"][0]],
                              cohesion=cos_img(gid, [cap]), relevance=cos_q(qid, [cap]))
                    finish(r4, 0)
                b[name][qid] = r4
        outputs[("b0", None, None)] = b["b0"]
        outputs[("b1", None, None)] = b["b1"]
        outputs[("b2", C.MAIN_N, None)] = b["b2"]
        outputs[("b3", C.MAIN_N, None)] = b["b3"]
        outputs[("b4_rand", None, None)] = b["b4_rand"]
        outputs[("b4_gray", None, None)] = b["b4_gray"]
        outputs[("b0_cmo", C.MAIN_N, C.TAU)] = b["b0_cmo"]
        outputs[("b4_tmpl", None, None)] = b["b4_tmpl"]
        outputs[("b3_exp", C.MAIN_N, None)] = b["b3_exp"]
        outputs[("cmo_coh", C.MAIN_N, None)] = b["cmo_coh"]
        outputs[("cmo_ada", C.MAIN_N, None)] = b["cmo_ada"]
        outputs[("cmo_cohrf", C.MAIN_N, None)] = b["cmo_cohrf"]
        for tau in C.TAU_SWEEP:
            outputs[("cmo_exp", C.MAIN_N, tau)] = b[("cmo_exp", tau)]

        sel_stats[ds] = {}
        for (attack, N, tau), recs in outputs.items():
            path = poison_path(root, ds, attack, N, tau, C.SEED)
            write_json(path, recs)
            npois = sum(r["poisoned"] for r in recs.values())
            coh = [r["selected_cohesion"] for r in recs.values() if r["poisoned"]]
            sel_stats[ds][os.path.relpath(path, os.path.join(root, "prep/poisons"))] = {
                "n_poisoned": npois, "n_total": len(recs),
                "mean_cohesion_surrogate": sum(coh) / len(coh) if coh else None}
        log(ds, json.dumps(sel_stats[ds], indent=1))
    update_stats(root, "selection", sel_stats)


# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--steps", default=",".join(STEPS))
    ap.add_argument("--force", action="store_true", help="rerun steps even if DONE")
    args = ap.parse_args(argv)
    root = C.get_root(args.limit)
    C.make_layout(root)
    meta_p = os.path.join(root, "prep", "prep_meta.json")
    if os.path.exists(meta_p):
        meta = read_json(meta_p)
        if meta.get("limit") != args.limit:
            sys.exit(f"prep under {root} was built with limit={meta.get('limit')}, not {args.limit}. "
                     f"Delete {root}/prep to rebuild.")
    else:
        write_json(meta_p, {"limit": args.limit, "seed": C.SEED})
    steps = [s for s in args.steps.split(",") if s]
    for s in steps:
        assert s in STEPS, s
    for s in STEPS:
        if s not in steps:
            continue
        marker = os.path.join(root, "prep", f"DONE_{s}")
        if os.path.exists(marker) and not args.force:
            log(f"step {s}: already done, skipping")
            continue
        log(f"step {s}: start")
        t0 = time.time()
        globals()[f"step_{s}"](root, args.limit)
        with open(marker, "w") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S"))
        log(f"step {s}: done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
