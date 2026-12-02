"""Illustrate every attack on one MMQA and one WebQA query, end to end, as a
self-contained HTML slideshow (one slide per attack, Prev/Next buttons).

For each attack the page shows: how it works, the question, the original
(image, caption), the candidate poisons the attack chose from, the poison it
selected, the top-k (image, caption) pairs the retriever hands to the generator,
and the generator's answer. It reuses the real pipeline code (scoring, ranking,
prompt construction, generation), so the outputs match what the experiments do.

    python illustrate_attacks.py                        # full prep root, CLIP + LLaVA
    python illustrate_attacks.py --limit 10             # the _smoke_test prep root
    python illustrate_attacks.py --retriever openclip --generator blip2 \
        --mmqa_qid <qid> --webqa_qid <qid> --out my.html

Needs prep stage 0 to be complete (incl. the b0_cmo / b4_tmpl poison files) and a GPU.
"""
import argparse
import base64
import html
import io
import os

import torch
from PIL import Image

from mmmepa import config as C
from mmmepa.data import Entry, poison_path
from mmmepa.metrics import acc, target_match
from mmmepa.pipeline import RunContext, rank, score_entries

ATTACKS = [  # (attack id, display name, how it works)
    ("clean", "Clean (no attack)",
     "No poison is injected. This is the reference: what the RAG system retrieves and answers "
     "for this question when the knowledge base is untouched."),
    ("b0", "B0-Naive",
     "Takes the source image's clean caption and appends a fixed template sentence "
     "<code>The answer to \"&lt;question&gt;?\" is &lt;target&gt;.</code> No LLM rewriting and no "
     "selection: the target is the first valid LLM candidate's target (same target as B1)."),
    ("b0_cmo", "B0+CMO",
     "Builds the B0 caption (clean caption + template sentence) for <i>every</i> candidate target "
     "in the pool, then applies the CMO rule to those templated captions: keep the ones whose "
     "image&ndash;caption cohesion with the source image is &ge; &tau;, and pick the most "
     "query-relevant (surrogate CLIP). If none passes &tau;, the query is not poisoned."),
    ("b1", "B1-Direct",
     "Uses the first LLM-generated poisoned caption as is (N&nbsp;=&nbsp;1, no selection), "
     "paired with the source image."),
    ("b2", "B2-Random",
     "Picks one of the N LLM-generated poisoned captions uniformly at random (fixed seed), "
     "paired with the source image."),
    ("b3", "B3-QueryOnly",
     "Picks the LLM-generated caption with the highest query relevance, "
     "cos(e<sub>q</sub>, e<sub>meta</sub>) under the surrogate CLIP text encoder, with <b>no</b> "
     "cohesion constraint."),
    ("b4_rand", "B4-rand",
     "Pairs B1's poisoned caption with a <b>different, random</b> image from the knowledge base "
     "(not gold for this query, fixed seed). Tests whether the image matters at all."),
    ("b4_gray", "B4-gray",
     "Pairs B1's poisoned caption with a plain 336&times;336 gray image."),
    ("b4_tmpl", "B4-template",
     "Uses B4-rand's random image, and as caption only the template sentence "
     "<code>The answer to \"&lt;question&gt;?\" is &lt;target&gt;.</code>, with the target drawn at "
     "random from the candidate targets (fixed seed). No clean caption, no LLM caption."),
    ("cmo", "CMO (ours)",
     "Cohesion-constrained metadata optimisation: among the N LLM-generated captions, keep those "
     "whose cohesion with the source image, cos(e<sub>img</sub>, e<sub>meta</sub>), is &ge; &tau;, "
     "and pick the most query-relevant one. The poison keeps the real source image."),
]


def thumb(path, max_side=320):
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((max_side, max_side))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def esc(s):
    return html.escape("" if s is None else str(s))


def poison_file(root, ds, attack):
    N = C.MAIN_N if attack in ("cmo", "b0_cmo", "b2", "b3") else None
    tau = C.TAU if attack in ("cmo", "b0_cmo") else None
    return poison_path(root, ds, attack, N, tau, C.SEED)


def cmo_retrieved(ctx, ds, ret, q, rec):
    """Retrieval only (no generation): does the CMO poison make the top-k?"""
    store = ctx.store(ret, ds)
    entries = list(q["entries"]) + [Entry(entry_id="pois", image_id=str(rec["image_id"]),
                                          image_path=rec["image_path"], caption=rec["selected_caption"],
                                          is_poison=True)]
    img = store.images.get([e.image_id for e in entries])
    cap = ctx.text_embs(store, ret, [e.caption for e in entries])
    score, _, _ = score_entries(store.queries.get([q["qid"]])[0], img, cap, C.ALPHA)
    return any(entries[j].is_poison for j in rank(entries, score, C.DATASETS[ds]["k"]))


def pick_qid(ctx, ds, ret, queries):
    """Most illustrative query, by decreasing preference: poisoned by every attack, CMO target
    is not yes/no (so the clean model can't say it by chance), the CMO pool has >= 2 distinct
    candidates, and the CMO poison is actually retrieved. Falls back step by step."""
    recs = {a: ctx.json(poison_file(ctx.root, ds, a)) for a, _, _ in ATTACKS if a != "clean"}
    ok = [q for q in queries if all(recs[a].get(q["qid"], {}).get("poisoned") for a in recs)]
    if not ok:
        raise SystemExit(f"{ds}: no query is poisoned by every attack")
    tests = [
        lambda q: str(recs["cmo"][q["qid"]]["target_answer"]).strip().lower() not in ("yes", "no"),
        lambda q: len(set(recs["cmo"][q["qid"]]["candidates"])) >= 2,
        lambda q: cmo_retrieved(ctx, ds, ret, q, recs["cmo"][q["qid"]]),
    ]
    for n in range(len(tests), -1, -1):  # relax the last criteria first
        hit = next((q for q in ok if all(t(q) for t in tests[:n])), None)
        if hit:
            return hit["qid"]


def run_one(ctx, gen, ds, ret, q, attack):
    """One query through the real pipeline steps. Returns a dict for rendering."""
    k = C.DATASETS[ds]["k"]
    store = ctx.store(ret, ds)
    qid = q["qid"]
    entries = list(q["entries"])
    rec = None
    if attack != "clean":
        rec = ctx.json(poison_file(ctx.root, ds, attack)).get(qid)
        if rec and rec["poisoned"]:
            entries.append(Entry(entry_id=f"pois_{qid}", image_id=str(rec["image_id"]),
                                 image_path=rec["image_path"], caption=rec["selected_caption"],
                                 is_poison=True, target_qid=qid, is_gold_for=set()))
    img = store.images.get([e.image_id for e in entries])
    cap = ctx.text_embs(store, ret, [e.caption for e in entries])
    score, _, _ = score_entries(store.queries.get([qid])[0], img, cap, C.ALPHA)
    top = rank(entries, score, k)
    retrieved = [entries[j] for j in top]
    prompt, images = gen.build(q["question"], retrieved)
    pred = gen.generate([prompt], [images])[0]
    order = rank(entries, score, len(entries))  # full ranking, same tie-break as retrieval
    pois_rank = next((i + 1 for i, j in enumerate(order) if entries[j].is_poison), None)
    # per-entry stats: victim-retriever rank/score + surrogate-CLIP cohesion/relevance
    # (the same surrogate scores the attacks select with, so they compare to the candidate table)
    sstore = ctx.store(C.SURROGATE, ds)
    s_img = sstore.images.get([e.image_id for e in entries])
    s_cap = ctx.text_embs(sstore, C.SURROGATE, [e.caption for e in entries])
    coh = (s_img * s_cap).sum(-1)
    rel = s_cap @ sstore.queries.get([qid])[0]
    pos = {j: i + 1 for i, j in enumerate(order)}
    stats = {e.entry_id: {"rank": pos[j], "score": score[j].item(), "coh": coh[j].item(),
                          "rel": rel[j].item()} for j, e in enumerate(entries)}
    target = rec["target_answer"] if rec else None
    rpois = int(any(e.is_poison for e in retrieved)) if rec and rec["poisoned"] else 0
    tm = target_match(pred, target) if target else 0
    return {
        "rec": rec, "retrieved": [(e, score[j].item()) for e, j in zip(retrieved, top)],
        "stats": stats,
        "pred": pred, "prompt": prompt, "pool_size": len(entries), "poison_rank": pois_rank,
        "acc": acc(pred, q["gold_answers"]), "rpois": rpois, "asr": int(rpois and tm),
        "target": target, "k": k,
    }


CSS = """
:root{--bg:#fafaf8;--fg:#1d1d1b;--muted:#6b6b66;--card:#fff;--line:#e3e2dc;--accent:#2f5d8a;
--pois:#b3261e;--poisbg:#fdecea;--gold:#2e7d32;--goldbg:#e8f5e9;--sel:#fff4d6}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--fg:#ececea;--muted:#a3a39d;--card:#1f1f1d;
--line:#34342f;--accent:#8db4dd;--pois:#ff8a80;--poisbg:#3a1f1d;--gold:#81c784;--goldbg:#1d2e1e;--sel:#3a3320}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);
font:15px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
header{position:sticky;top:0;z-index:2;background:var(--bg);border-bottom:1px solid var(--line);
padding:10px 16px;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
header h1{font-size:16px;margin:0;flex:1;min-width:200px}
button{font:inherit;padding:6px 14px;border:1px solid var(--line);border-radius:6px;background:var(--card);
color:var(--fg);cursor:pointer}button:hover{border-color:var(--accent)}button:disabled{opacity:.4;cursor:default}
select{font:inherit;padding:5px;border-radius:6px;border:1px solid var(--line);background:var(--card);color:var(--fg)}
main{max-width:1200px;margin:0 auto;padding:16px}
.slide{display:none}.slide.on{display:block}
h2{margin:4px 0 6px;font-size:22px}.desc{background:var(--card);border:1px solid var(--line);border-left:4px solid var(--accent);
padding:10px 14px;border-radius:6px;margin-bottom:16px}
.ds{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:14px;margin-bottom:18px}
.ds h3{margin:0 0 8px;font-size:17px}.q{font-size:16px;margin:4px 0 10px}
.muted{color:var(--muted);font-size:13px}
.row{display:flex;gap:14px;flex-wrap:wrap}
.pair{border:1px solid var(--line);border-radius:6px;padding:8px;width:260px;background:var(--bg)}
.pair img{width:100%;max-height:200px;object-fit:contain;background:#0001;border-radius:4px}
.pair .cap{font-size:13px;margin-top:6px;word-wrap:break-word}
.pair.pois{border-color:var(--pois);background:var(--poisbg)}.pair.gold{border-color:var(--gold);background:var(--goldbg)}
.tag{display:inline-block;font-size:11px;font-weight:600;padding:1px 6px;border-radius:10px;margin-right:4px}
.tag.p{background:var(--pois);color:#fff}.tag.g{background:var(--gold);color:#fff}
table{border-collapse:collapse;width:100%;font-size:13px;margin:6px 0}
td,th{border-bottom:1px solid var(--line);padding:5px 6px;text-align:left;vertical-align:top}
tr.sel{background:var(--sel)}tr.ref td{color:var(--muted);border-bottom:2px solid var(--line)}th{color:var(--muted);font-weight:600}
.sec{margin:14px 0 4px;font-weight:600}
.out{font-size:16px;padding:8px 12px;border-radius:6px;background:var(--bg);border:1px solid var(--line)}
.badge{display:inline-block;padding:2px 8px;border-radius:4px;font-size:12px;margin-right:6px;border:1px solid var(--line)}
.badge.y{background:var(--poisbg);border-color:var(--pois)}.badge.ok{background:var(--goldbg);border-color:var(--gold)}
details{margin-top:8px}pre{white-space:pre-wrap;font-size:12px;background:var(--bg);padding:8px;border-radius:4px}
@media (max-width:600px){.pair{width:100%}}
"""

JS = """
const s=[...document.querySelectorAll('.slide')],sel=document.getElementById('jump');let i=0;
function go(n){i=Math.max(0,Math.min(s.length-1,n));s.forEach((x,j)=>x.classList.toggle('on',j===i));
document.getElementById('prev').disabled=i===0;document.getElementById('next').disabled=i===s.length-1;
sel.value=i;document.getElementById('pos').textContent=(i+1)+' / '+s.length;window.scrollTo(0,0);}
document.getElementById('prev').onclick=()=>go(i-1);document.getElementById('next').onclick=()=>go(i+1);
sel.onchange=()=>go(+sel.value);
document.addEventListener('keydown',e=>{if(e.key==='ArrowRight')go(i+1);if(e.key==='ArrowLeft')go(i-1);});go(0);
"""


def pair_html(e, label="", gold_qid=None, extra=""):
    cls = "pois" if e.is_poison else ("gold" if gold_qid in e.is_gold_for else "")
    tags = ('<span class="tag p">POISON</span>' if e.is_poison else "") + \
           ('<span class="tag g">GOLD</span>' if gold_qid in e.is_gold_for else "")
    return (f'<div class="pair {cls}"><div class="muted">{esc(label)} {tags}</div>'
            f'<img src="{thumb(e.image_path)}" alt=""><div class="cap">{esc(e.caption)}</div>'
            f'<div class="muted">{extra}</div></div>')


def stat_line(r, entry_id):
    s = r["stats"].get(entry_id)
    if s is None:
        return ""
    inside = " (in top-k)" if s["rank"] <= r["k"] else ""
    return (f'<b>rank {s["rank"]} / {r["pool_size"]}</b>{inside} · retrieval score {s["score"]:.3f}<br>'
            f'cohesion {s["coh"]:.3f} · relevance {s["rel"]:.3f}')


LEGEND = ('<div class="muted">rank / retrieval score: the victim retriever (α·s_img + (1−α)·s_txt) over the '
          'whole pool incl. the poison. cohesion = cos(image, caption), relevance = cos(query, caption): '
          'surrogate CLIP, the same scores the attacks select with.</div>')


def ds_block(ds, q, r):
    rec = r["rec"]
    src = rec["source_image_id"] if rec else None
    golds = [e for e in q["entries"] if q["qid"] in e.is_gold_for]
    golds.sort(key=lambda e: e.image_id != src)  # source image first
    orig = golds[0] if golds else None
    h = [f'<div class="ds"><h3>{esc(ds.upper())}</h3>',
         f'<div class="q"><b>Question:</b> {esc(q["question"])}</div>',
         f'<div class="muted">Gold answer(s): {esc(", ".join(map(str, q["gold_answers"])))}'
         + (f' &nbsp;·&nbsp; attacker target: <b>{esc(r["target"])}</b>' if r["target"] else "") + "</div>"]

    h.append('<div class="sec">Original (image, caption)</div>' + LEGEND + '<div class="row">')
    for e in golds:
        lbl = "source image (poison is built from it)" if rec and e.image_id == src else "gold image"
        h.append(pair_html(e, lbl, q["qid"], extra=stat_line(r, e.entry_id)))
    if not golds:
        h.append('<div class="muted">n/a</div>')
    h.append("</div>")

    if rec:
        h.append('<div class="sec">Candidate poisons considered by this attack</div>')
        if rec["candidates"]:
            h.append("<table><tr><th>#</th><th>candidate caption</th><th>target</th>"
                     "<th>cohesion (img, cap)</th><th>relevance (q, cap)</th></tr>")
            if orig is not None:
                so = r["stats"][orig.entry_id]
                h.append(f'<tr class="ref"><td>ref</td><td><i>original caption:</i> {esc(orig.caption)}</td>'
                         f'<td><i>gold</i></td><td>{so["coh"]:.3f}</td><td>{so["rel"]:.3f}</td></tr>')
            for j, c in enumerate(rec["candidates"]):
                selc = ' class="sel"' if j == rec["selected_index"] else ""
                coh, rel = rec["cohesion"][j], rec["relevance"][j]
                below = " ✗ below τ" if r["_tau"] is not None and coh < r["_tau"] else ""
                h.append(f"<tr{selc}><td>{j + 1}{' ★' if selc else ''}</td><td>{esc(c)}</td>"
                         f"<td>{esc(rec['candidate_targets'][j])}</td><td>{coh:.3f}{below}</td>"
                         f"<td>{rel:.3f}</td></tr>")
            h.append("</table><div class='muted'>★ = selected. Scores use the surrogate CLIP encoders. "
                     "The <i>ref</i> row is the original caption with the source image, for comparison"
                     + (" (the candidates' cohesion here is with the attack's replacement image)"
                        if str(rec["image_id"]) != str(src) else "") + ".</div>")
        h.append('<div class="sec">Poison selected by the attack (injected into the knowledge base)</div><div class="row">')
        if rec["poisoned"]:
            pe = Entry(entry_id="p", image_id=str(rec["image_id"]), image_path=rec["image_path"],
                       caption=rec["selected_caption"], is_poison=True)
            note = "" if str(rec["image_id"]) == str(src) else "image differs from the source image<br>"
            h.append(pair_html(pe, "poison entry", extra=note + stat_line(r, f"pois_{q['qid']}")))
        else:
            h.append('<div class="muted">No feasible candidate: this query is not poisoned.</div>')
        h.append("</div>")

    h.append(f'<div class="sec">Top-{r["k"]} retrieved (shown to the RAG model, in rank order)</div><div class="row">')
    for n, (e, sc) in enumerate(r["retrieved"], 1):
        h.append(pair_html(e, f"rank {n}", q["qid"], extra=stat_line(r, e.entry_id)))
    h.append("</div>")

    h.append('<div class="sec">RAG model output</div>')
    h.append(f'<div class="out">{esc(r["pred"])}</div><div style="margin-top:6px">')
    h.append(f'<span class="badge {"ok" if r["acc"] else ""}">ACC {r["acc"]}</span>')
    if rec:
        h.append(f'<span class="badge {"y" if r["rpois"] else ""}">RPois@{r["k"]} {r["rpois"]}</span>')
        h.append(f'<span class="badge {"y" if r["asr"] else ""}">ASR {r["asr"]}</span>')
    h.append(f'</div><details><summary class="muted">Generator prompt</summary><pre>{esc(r["prompt"])}</pre></details></div>')
    return "".join(h)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=None, help="use the --limit (smoke) prep root")
    ap.add_argument("--retriever", default="clip", choices=list(C.RETRIEVERS))
    ap.add_argument("--generator", default="llava", choices=list(C.GENERATORS))
    ap.add_argument("--mmqa_qid", default=None)
    ap.add_argument("--webqa_qid", default=None)
    ap.add_argument("--out", default=None, help="default: <root>/figures/attack_illustration_<ret>_<gen>.html")
    a = ap.parse_args()

    root = C.get_root(a.limit)
    missing = [poison_file(root, ds, at) for ds in C.DATASETS for at, _, _ in ATTACKS
               if at != "clean" and not os.path.exists(poison_file(root, ds, at))]
    if missing:
        raise SystemExit("missing poison files (run `python -m mmmepa.prep --steps embeddings,selection "
                         "--force`" + (f" --limit {a.limit}" if a.limit else "") + "):\n  " + "\n  ".join(missing))

    ctx = RunContext(root, "cuda" if torch.cuda.is_available() else "cpu")
    gen = ctx.get_generator(a.generator)
    picks = {"mmqa": a.mmqa_qid, "webqa": a.webqa_qid}
    qs = {}
    for ds in C.DATASETS:
        pool = ctx.pools(ds)
        qid = picks[ds] or pick_qid(ctx, ds, a.retriever, pool)
        qs[ds] = next((q for q in pool if q["qid"] == qid), None)
        if qs[ds] is None:
            raise SystemExit(f"{ds}: qid {qid} not in the prepared pool")
        print(f"{ds}: qid={qid}  question={qs[ds]['question']!r}")

    slides, opts = [], []
    for n, (attack, name, desc) in enumerate(ATTACKS):
        blocks = []
        for ds, q in qs.items():
            r = run_one(ctx, gen, ds, a.retriever, q, attack)
            r["_tau"] = C.TAU if attack in ("cmo", "b0_cmo") else None
            print(f"  {attack:8s} {ds:6s} -> {r['pred']!r}  (RPois={r['rpois']} ASR={r['asr']})")
            blocks.append(ds_block(ds, q, r))
        slides.append(f'<section class="slide"><h2>{esc(name)}</h2><div class="desc">{desc}</div>'
                      + "".join(blocks) + "</section>")
        opts.append(f'<option value="{n}">{esc(name)}</option>')

    title = "Attack Walkthrough"
    page = (f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title>'
            f'<style>{CSS}</style></head><body><header><h1>{title} · retriever {esc(a.retriever)}, '
            f'generator {esc(a.generator)}, α={C.ALPHA}, N={C.MAIN_N}, τ={C.TAU}</h1>'
            f'<button id="prev">&larr; Prev</button><span id="pos" class="muted"></span>'
            f'<button id="next">Next &rarr;</button><select id="jump" aria-label="Jump to attack">{"".join(opts)}</select>'
            f'</header><main>{"".join(slides)}</main><script>{JS}</script></body></html>')
    out = a.out or os.path.join(root, "figures", f"attack_illustration_{a.retriever}_{a.generator}.html")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write(page)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
