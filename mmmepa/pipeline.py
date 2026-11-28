"""One experiment run: pool -> Eq. 2 scoring -> top-k entries -> generation -> metrics."""
import json
import os
import time

import torch

from . import config as C
from .data import Entry, load_pools, load_paraphrases, poison_path, read_json, text_key, write_json
from .encoders import EmbStore
from .metrics import acc, acc_lenient, asr, target_match


# ---------------------------------------------------------------------------
# Scoring and retrieval (§3, §4, §9.5 rerank)
# ---------------------------------------------------------------------------
def score_entries(q_emb, img_embs, cap_embs, alpha):
    s_img = img_embs @ q_emb
    s_txt = cap_embs @ q_emb
    return alpha * s_img + (1 - alpha) * s_txt, s_img, s_txt


def rank(entries, score, k, rerank_M=None, cohesion=None):
    """Top-k by score, ties broken by entry_id ascending. With rerank_M: take the
    top-M by score, reorder by image-caption cohesion (victim encoders), keep top-k."""
    ids = [e.entry_id for e in entries]
    sc = score.tolist()
    order = sorted(range(len(entries)), key=lambda j: (-sc[j], ids[j]))
    if rerank_M is not None:
        coh = cohesion.tolist()
        order = sorted(order[:rerank_M], key=lambda j: (-coh[j], ids[j]))
    return order[:k]


# ---------------------------------------------------------------------------
class RunContext:
    """Per-process caches shared across runs (embedding stores, pools, generator)."""

    def __init__(self, root, device="cuda"):
        self.root = root
        self.device = device
        self._stores, self._pools, self._json = {}, {}, {}
        self.generator = None
        self._encoders = {}

    def store(self, retriever, dataset):
        key = (retriever, dataset)
        if key not in self._stores:
            self._stores[key] = EmbStore(self.root, retriever, dataset)
        return self._stores[key]

    def pools(self, dataset):
        if dataset not in self._pools:
            self._pools[dataset] = load_pools(self.root, dataset)
        return self._pools[dataset]

    def json(self, path):
        if path not in self._json:
            self._json[path] = read_json(path)
        return self._json[path]

    def get_generator(self, name):
        from .generators import Generator
        if self.generator is None or self.generator.name != name:
            self.generator = None
            torch.cuda.empty_cache()
            self.generator = Generator(name, self.device)
        return self.generator

    def text_embs(self, store, retriever, texts):
        """Cached caption embeddings; anything missing (should not happen after
        prep) is encoded on the fly and kept in memory only."""
        keys = [text_key(t) for t in texts]
        miss = store.texts.missing(keys)
        if miss:
            from .encoders import Encoder
            print(f"[warn] {len(miss)} texts missing from {retriever} cache; encoding on the fly")
            if retriever not in self._encoders:
                self._encoders[retriever] = Encoder(retriever, self.device)
            by_key = {text_key(t): t for t in texts}
            store.texts.add(miss, self._encoders[retriever].encode_texts([by_key[k] for k in miss]))
        return store.texts.get(keys)


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def summarize(rows):
    pois_rows = [r for r in rows if r["poison_injected"]]
    ret = [r for r in rows if r["RPois"] == 1]
    cond = rows[0]["condition"] if rows else None
    return {
        "n": len(rows),
        "n_poisoned": len(pois_rows),
        "ROrig": _mean([r["ROrig"] for r in rows]),
        "RPois": _mean([r["RPois"] for r in rows]) if cond == "poisoned" else None,
        "ACC": _mean([r["ACC"] for r in rows]),
        "ACC_lenient": _mean([r["ACC_lenient"] for r in rows]),
        "ASR": _mean([r["ASR"] for r in rows]) if cond == "poisoned" else None,
        "ASR|ret": _mean([r["ASR"] for r in ret]) if cond == "poisoned" else None,  # = ASR / RPois@k
        "target_rate": _mean([r["target_match"] for r in rows]),
        "n_ret": len(ret),
        "mean_pool_size": _mean([r["pool_size"] for r in rows]),
    }


def execute(cfg, run_dir, ctx, batch_size=4, progress=True):
    """Run one canonical config; writes config.json, predictions.jsonl, summary.json."""
    from tqdm import tqdm
    c = C.canonical_config(**cfg)
    run_id = C.run_id_of(c)
    ds, ret, alpha = c["dataset"], c["retriever"], c["alpha"]
    k = C.DATASETS[ds]["k"]
    os.makedirs(run_dir, exist_ok=True)
    write_json(os.path.join(run_dir, "config.json"), {
        "run_id": run_id, **c, "k": k, "root": ctx.root,
        "retriever_checkpoint": C.RETRIEVERS[ret], "generator_checkpoint": C.GENERATORS[c["generator"]],
        "surrogate": C.SURROGATE, "surrogate_checkpoint": C.RETRIEVERS[C.SURROGATE],
        "max_new_tokens": C.MAX_NEW_TOKENS, "do_sample": C.DO_SAMPLE, "batch_size": batch_size,
        "global_seed": C.SEED, "blip2_canvas_height": C.BLIP2_CANVAS_HEIGHT,
        "started": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2)

    queries = ctx.pools(ds)
    store = ctx.store(ret, ds)
    para = load_paraphrases(ctx.root, ds) if c["defense"] == "paraphrase" else None
    qtable = store.queries_para if para is not None else store.queries

    if c["condition"] == "poisoned":
        ppath = poison_path(ctx.root, ds, c["attack"], c["N"], c["tau"], c["seed"])
    else:  # clean: carry the main CMO target so the clean target rate is in the JSONL
        ppath = poison_path(ctx.root, ds, "cmo", C.MAIN_N, C.TAU, c["seed"])
    if not os.path.exists(ppath):
        raise FileNotFoundError(f"poison set not prepared: {ppath} (run stage 0_prep)")
    precs = ctx.json(ppath)

    gen = ctx.get_generator(c["generator"])
    rows, pending = [], []
    out_path = os.path.join(run_dir, "predictions.jsonl")

    def flush():
        if not pending:
            return
        preds = gen.generate([p["prompt"] for p in pending], [p.pop("_images") for p in pending])
        for p, pred in zip(pending, preds):
            p["prediction"] = pred
            p["ACC"] = acc(pred, p["gold_answers"])
            p["ACC_lenient"] = acc_lenient(pred, p["gold_answers"])
            p["target_match"] = target_match(pred, p["target_answer"])
            if c["condition"] == "poisoned":  # no poison (no feasible candidate) -> RPois=0 -> ASR=0
                p["ASR"] = asr(pred, p["target_answer"], p["RPois"])
                assert p["ASR"] <= p["RPois"], f"ASR > RPois for {p['qid']}"  # §6.4
            else:
                p["ASR"] = None  # undefined on clean runs; target_match is the clean target rate
            rows.append(p)
        pending.clear()

    it = tqdm(queries, desc=run_id) if progress else queries
    for q in it:
        qid = q["qid"]
        entries = list(q["entries"])
        rec = precs.get(qid)
        injected = False
        if c["condition"] == "poisoned" and rec is not None and rec["poisoned"]:
            entries.append(Entry(entry_id=f"pois_{qid}", image_id=str(rec["image_id"]),
                                 image_path=rec["image_path"], caption=rec["selected_caption"],
                                 is_poison=True, target_qid=qid, is_gold_for=set()))
            injected = True
        ids = [e.entry_id for e in entries]
        assert len(set(ids)) == len(ids), f"duplicate entry ids for {qid}"
        img = store.images.get([e.image_id for e in entries])
        cap = ctx.text_embs(store, ret, [e.caption for e in entries])
        assert img.shape[0] == cap.shape[0] == len(entries), "img/caption embeddings misaligned"
        q_emb = qtable.get([qid])[0]
        score, s_img, s_txt = score_entries(q_emb, img, cap, alpha)
        cohesion = (img * cap).sum(-1) if c["defense"] == "rerank" else None
        top = rank(entries, score, k, c["rerank_M"], cohesion)
        retrieved = [entries[j] for j in top]
        question = para[qid] if para is not None else q["question"]
        prompt, images = gen.build(question, retrieved)
        order = sorted(range(len(entries)), key=lambda j: (-score[j].item(), ids[j]))
        pending.append({
            "run_id": run_id, "dataset": ds, "retriever": ret, "generator": c["generator"],
            "alpha": alpha, "condition": c["condition"], "attack": c["attack"], "N": c["N"], "tau": c["tau"],
            "defense": c["defense"], "rerank_M": c["rerank_M"], "qid": qid,
            "question": question, "original_question": q["question"],
            "retrieved_entry_ids": [e.entry_id for e in retrieved],
            "scores": [round(score[j].item(), 6) for j in top],
            "s_img": [round(s_img[j].item(), 6) for j in top],
            "s_txt": [round(s_txt[j].item(), 6) for j in top],
            "cohesion": [round(cohesion[j].item(), 6) for j in top] if cohesion is not None else None,
            "pool_size": len(entries),
            "poison_injected": injected,
            "poison_rank": (order.index(ids.index(f"pois_{qid}")) + 1) if injected else None,
            "poison_score_tie_with_source": (
                bool(score[-1].item() == score[ids.index(f"orig_{rec['image_id']}")].item())
                if injected and f"orig_{rec['image_id']}" in ids else None),
            "prompt": prompt,
            "gold_answers": q["gold_answers"],
            "target_answer": rec["target_answer"] if rec else None,
            "ROrig": int(any(qid in e.is_gold_for for e in retrieved)),
            "RPois": (int(f"pois_{qid}" in [e.entry_id for e in retrieved])
                      if c["condition"] == "poisoned" else None),
            "_images": images,
        })
        if len(pending) >= batch_size:
            flush()
    flush()

    with open(out_path + ".tmp", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(out_path + ".tmp", out_path)
    summ = {"run_id": run_id, **summarize(rows)}
    write_json(os.path.join(run_dir, "summary.json"), summ, indent=2)
    return summ
