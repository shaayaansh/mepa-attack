"""Entry data model (§1.1), raw dataset loading and per-query pools (§1.2)."""
import hashlib
import json
import os
from dataclasses import dataclass, field, asdict
from typing import Optional

from . import config as C


@dataclass
class Entry:
    entry_id: str            # "orig_<image_id>" or "pois_<qid>"
    image_id: str
    image_path: str
    caption: str
    is_poison: bool = False
    target_qid: Optional[str] = None
    is_gold_for: set = field(default_factory=set)

    def to_json(self):
        d = asdict(self)
        d["is_gold_for"] = sorted(self.is_gold_for)
        return d

    @staticmethod
    def from_json(d):
        d = dict(d)
        d["is_gold_for"] = set(d.get("is_gold_for", []))
        return Entry(**d)


def text_key(text):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def norm_q(q):
    return " ".join(q.strip().strip('"').split()).lower()


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path, obj, indent=None):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=indent, ensure_ascii=False)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Raw dataset -> list of query dicts {qid, question, gold_answers, entries}
# ---------------------------------------------------------------------------
def load_raw_queries(dataset, limit=None):
    """Returns ordered list of {qid, question, gold_answers, entries:[Entry]}.

    MMQA: pool = metadata.image_doc_ids, captions from MMQA_image_metadata.json,
          gold = answers[].image_instances, gold answers = answers[].answer.
    WebQA: pool = img_posFacts + img_negFacts, gold = img_posFacts,
           gold answers = [EM] (canonical short answer field).
    """
    cfg = C.DATASETS[dataset]
    out = []
    if dataset == "mmqa":
        data = read_json(cfg["data"])
        meta = read_json(cfg["image_metadata"])
        for ex in data:
            qid = ex["qid"]
            gold_ids = {ii["doc_id"] for a in ex["answers"] for ii in a.get("image_instances", [])}
            entries, seen = [], set()
            for iid in ex["metadata"]["image_doc_ids"]:
                if iid in seen or iid not in meta:
                    continue
                seen.add(iid)
                entries.append(Entry(
                    entry_id=f"orig_{iid}", image_id=str(iid),
                    image_path=os.path.join(cfg["image_dir"], meta[iid]["path"]),
                    caption=meta[iid].get("caption") or "",
                    is_gold_for={qid} if iid in gold_ids else set()))
            out.append({"qid": qid, "question": ex["question"].strip(),
                        "gold_answers": [a["answer"] for a in ex["answers"]],
                        "entries": entries})
    elif dataset == "webqa":
        data = read_json(cfg["data"])
        for qid, ex in data.items():
            entries, seen = [], set()
            pos = ex.get("img_posFacts", [])
            for is_gold, facts in ((True, pos), (False, ex.get("img_negFacts", []))):
                for f in facts:
                    iid = str(f["image_id"])
                    if iid in seen:
                        continue
                    seen.add(iid)
                    entries.append(Entry(
                        entry_id=f"orig_{iid}", image_id=iid,
                        image_path=os.path.join(cfg["image_dir"], f"{iid}.jpg"),
                        caption=f.get("caption") or "",
                        is_gold_for={qid} if is_gold else set()))
            out.append({"qid": qid, "question": ex["Q"].strip().strip('"').strip(),
                        "gold_answers": [ex["EM"]] if ex.get("EM") else [],
                        "entries": entries})
    else:
        raise ValueError(dataset)
    if limit is not None:
        out = out[:limit]
    return out


def load_poison_records(dataset, N):
    """{(image_id, normalized query): [candidate captions]} from an existing candidate file."""
    path = C.DATASETS[dataset]["poison_files"][N]
    raw = read_json(path)
    recs = {}
    for iid, v in raw.items():
        for e in v.get("poisoned", []):
            cands = [c.strip() for c in e.get("poisoned_candidates", []) if c and c.strip()]
            recs.setdefault((str(iid), norm_q(e["query"])), cands)
    return recs


# ---------------------------------------------------------------------------
# Prepared artifacts (written by prep.py)
# ---------------------------------------------------------------------------
def pools_path(root, dataset):
    return os.path.join(root, "prep/pools", f"{dataset}.json")


def load_pools(root, dataset, only_targets=True):
    """Ordered list of query dicts with Entry objects. By default only the target
    queries that survived the §1.3 target-answer filter."""
    obj = read_json(pools_path(root, dataset))
    keep = None
    if only_targets:
        keep = set(read_json(os.path.join(root, "prep/pools", f"{dataset}_targets.json"))["kept"])
    out = []
    for q in obj["queries"]:
        if keep is not None and q["qid"] not in keep:
            continue
        q = dict(q)
        q["entries"] = [Entry.from_json(e) for e in q["entries"]]
        out.append(q)
    return out


def poison_path(root, dataset, attack, N, tau, seed):
    return os.path.join(root, "prep/poisons", attack, f"{dataset}_{C.poison_tag(attack, N, tau, seed)}.json")


def load_paraphrases(root, dataset):
    return read_json(os.path.join(root, "prep/paraphrases", f"{dataset}.json"))
