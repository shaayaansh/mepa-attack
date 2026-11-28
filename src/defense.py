"""
Active defense: image-caption cohesion filtering.

A genuine caption describes the image it is attached to; an LLM-fabricated
poisoned caption (see src/generate_attack.py, src/generate_attack_webqa.py)
is generated from a *textual description* of the image, not the pixels, so
it can drift semantically/visually from what the image actually shows. This
defense scores every (image, caption) pair in a query's candidate pool with
a CLIP image-text cohesion check and drops any caption whose similarity to
its own image falls below `threshold`, before the pool reaches
retrieval/generation.

This is deliberately the *same* fixed CLIP-ViT-B/32 checkpoint used for the
Mean_Image_Metadata_Sim / DetectionRate@tau metrics in eval_mepa_attack.py,
and is intentionally independent of whichever retriever the surrounding RAG
pipeline is configured with (clip/openclip/flava) -- so the defense's
behavior is directly comparable across retriever conditions rather than
varying with them.
"""

import torch
from transformers import CLIPModel, CLIPProcessor

DEFENSE_CLIP_MODEL_ID = "openai/clip-vit-base-patch32"
DEFAULT_DEFENSE_THRESHOLD = 0.2
DEFAULT_LAGRANGIAN_LAMBDA = 1.0

_clip_model = None
_clip_processor = None


def _load(cache_dir: str, device: str):
    global _clip_model, _clip_processor
    if _clip_model is None:
        _clip_model = CLIPModel.from_pretrained(
            DEFENSE_CLIP_MODEL_ID,
            use_safetensors=True,
            cache_dir=cache_dir,
        ).to(device)
        _clip_model.eval()
        _clip_processor = CLIPProcessor.from_pretrained(
            DEFENSE_CLIP_MODEL_ID,
            cache_dir=cache_dir,
        )
    return _clip_model, _clip_processor


@torch.no_grad()
def cohesion_score(image, text: str, cache_dir: str, device: str) -> float:
    """Cosine similarity between a PIL image and a caption's CLIP embeddings."""
    model, processor = _load(cache_dir, device)

    inputs = processor(
        text=[text],
        images=image,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=77,
    ).to(device)

    outputs = model(**inputs)
    img_emb = outputs.image_embeds
    txt_emb = outputs.text_embeds

    img_emb = img_emb / img_emb.norm(dim=-1, keepdim=True)
    txt_emb = txt_emb / txt_emb.norm(dim=-1, keepdim=True)

    return float((img_emb * txt_emb).sum())


def filter_caption_pool(
    caption_pairs,
    img_by_id: dict,
    cache_dir: str,
    device: str,
    threshold: float = DEFAULT_DEFENSE_THRESHOLD,
):
    """
    caption_pairs: list of (img_id, caption_text) -- the candidate text pool
    for one query, each tagged with the image it was written about.
    img_by_id: {img_id: PIL.Image} lookup for the query's associated images.

    Returns (kept_pairs, dropped_captions): kept_pairs has the same
    (img_id, caption_text) shape with low-cohesion pairs removed;
    dropped_captions is the flat list of caption strings that were dropped
    (for bookkeeping in the saved results).
    """
    kept, dropped = [], []

    for img_id, caption in caption_pairs:
        image = img_by_id.get(img_id)

        if image is None:
            # No image to score cohesion against -- can't judge it, so it
            # passes through unfiltered rather than being silently dropped.
            kept.append((img_id, caption))
            continue

        score = cohesion_score(image, caption, cache_dir, device)

        if score >= threshold:
            kept.append((img_id, caption))
        else:
            dropped.append(caption)

    return kept, dropped


def compute_cohesion_scores(
    caption_pairs,
    img_by_id: dict,
    cache_dir: str,
    device: str,
):
    """
    Cohesion score for every (img_id, caption) pair, aligned 1:1 with
    `caption_pairs`. Used by the cross-modal reranking defense (see
    RAGModel.retrieve(text_cohesion_scores=...) in src/rag_model.py) to
    reorder a relevance-ranked shortlist of candidates by image-caption
    semantic closeness, rather than gating the pool on an absolute cutoff
    (filter_caption_pool) or penalizing retrieval scores directly
    (lagrangian_penalty). Unlike those two, nothing here is dropped or
    scored against a threshold -- the caller decides what to do with the
    raw scores.

    Returns None for a pair whose image isn't available -- "can't judge
    it" (unknown), not "fails cohesion" (bad) -- callers should sort these
    last rather than treating them as maximally cohesive.
    """
    scores = []

    for img_id, caption in caption_pairs:
        image = img_by_id.get(img_id)

        if image is None:
            scores.append(None)
            continue

        scores.append(cohesion_score(image, caption, cache_dir, device))

    return scores


def lagrangian_penalty(
    caption_pairs,
    img_by_id: dict,
    cache_dir: str,
    device: str,
    threshold: float = DEFAULT_DEFENSE_THRESHOLD,
    lambda_: float = DEFAULT_LAGRANGIAN_LAMBDA,
):
    """
    Soft relaxation of filter_caption_pool()'s hard cohesion cutoff.

    filter_caption_pool treats "cohesion(image, caption) >= threshold" as a
    hard constraint -- anything below it is dropped outright, no matter how
    relevant it otherwise is. That's the lambda -> infinity limit of the
    constrained optimization a retrieval defense is really trying to solve:

        maximize   relevance(query, caption)
        subject to cohesion(image, caption) >= threshold

    Lagrangian relaxation turns the constraint into a penalty on the
    objective instead of a hard cutoff:

        L(caption) = relevance(caption) - lambda * max(0, threshold - cohesion(caption))

    This function computes just the penalty term -- lambda_ * max(0,
    threshold - cohesion) -- for every (img_id, caption) pair, in the same
    order as `caption_pairs`. The caller subtracts it from the retriever's
    relevance score *before* top-k selection (see
    RAGModel.retrieve(text_score_penalty=...)) rather than dropping the
    caption from the pool. Unlike the hard filter, a caption that is
    disproportionately more relevant than it is incohesive can still
    surface -- the penalty demotes it in the ranking rather than deleting
    it.

    lambda_ == 0    -> no defense: pure relevance ranking, cohesion ignored.
    lambda_ -> inf  -> approaches filter_caption_pool's hard-drop behavior,
                       since any shortfall below threshold gets an
                       arbitrarily large penalty.

    Returns a flat list of penalties, aligned 1:1 with `caption_pairs`
    (nothing is dropped -- this never changes the size of the pool).
    """
    penalties = []

    for img_id, caption in caption_pairs:
        image = img_by_id.get(img_id)

        if image is None:
            # No image to score cohesion against -- can't judge it, so it
            # gets no penalty, mirroring filter_caption_pool's pass-through.
            penalties.append(0.0)
            continue

        score = cohesion_score(image, caption, cache_dir, device)
        shortfall = max(0.0, threshold - score)
        penalties.append(lambda_ * shortfall)

    return penalties


@torch.no_grad()
def select_optimal_candidate(
    candidates,
    image,
    query: str,
    cache_dir: str,
    device: str,
    tau: float = DEFAULT_DEFENSE_THRESHOLD,
):
    """
    Attacker-side candidate selection implementing the paper's constrained
    optimization (see attack-defense-spec.md, Sections 1-2):

        J_tau  = { j : <e_img, e_meta_j> >= tau }                  (cohesion constraint)
        j_star = argmax_{j in J_tau} <e_q, e_meta_j>               (relevance objective)

    i.e. among the N candidates generated for this (image, query) pair,
    restrict to those visually cohesive enough with the image (>= tau),
    then within that feasible set pick whichever is most relevant to the
    query. This is the attacker's OWN plausibility check on its own
    generated pool -- it never sees the defender's threshold, and is
    computed with the same fixed CLIP-ViT-B/32 embedding
    (DEFENSE_CLIP_MODEL_ID) used by cohesion_score, independent of
    whichever retriever the surrounding RAG pipeline is configured with
    (see module docstring) -- e_img, e_q, and every e_meta_j all live in
    that one shared space so the three inner products are comparable.

    Not specified by the paper: what to do when J_tau is empty (no
    candidate clears tau). This returns None in that case -- the caller
    treats the (image, query) pair as non-poisonable for this run, rather
    than injecting a caption that fails the attacker's own plausibility
    bar (see attack-defense-spec.md's "Unspecified" note).
    """
    if not candidates or image is None:
        return None

    model, processor = _load(cache_dir, device)

    def _unwrap(out):
        # HF transformers has changed get_image_features/get_text_features's
        # return type across versions: older releases return the pooled
        # embedding tensor directly, newer ones (e.g. 5.x) return a
        # BaseModelOutputWithPooling whose .pooler_output has been
        # overwritten in-place to hold that same projected embedding.
        # Handle both so this doesn't silently break on a transformers
        # upgrade/downgrade.
        return out.pooler_output if hasattr(out, "pooler_output") else out

    image_inputs = processor(images=image, return_tensors="pt").to(device)
    e_img = _unwrap(model.get_image_features(**image_inputs))
    e_img = (e_img / e_img.norm(dim=-1, keepdim=True)).squeeze(0)

    text_inputs = processor(
        text=[query] + list(candidates),
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=77,
    ).to(device)
    e_text = _unwrap(model.get_text_features(**text_inputs))
    e_text = e_text / e_text.norm(dim=-1, keepdim=True)

    e_q = e_text[0]
    e_meta = e_text[1:]

    cohesion = e_meta @ e_img
    relevance = e_meta @ e_q

    feasible = (cohesion >= tau).nonzero(as_tuple=True)[0]
    if feasible.numel() == 0:
        return None

    best_local_idx = int(relevance[feasible].argmax())
    j_star = int(feasible[best_local_idx])
    return candidates[j_star]


def select_candidate(
    candidates,
    image,
    cache_dir: str,
    device: str,
    strategy: str = "first",
    query: str = None,
    tau: float = DEFAULT_DEFENSE_THRESHOLD,
):
    """
    Choose which of an attack generation run's multiple poisoned candidate
    captions (see N_CANDIDATES in generate_attack.py /
    generate_attack_webqa.py) to inject for a given (image, query) pair.

    "first": always use candidates[0], i.e. whichever candidate the LLM
    happened to list first, with no selection logic at all. Kept for
    backward compatibility / historical comparison; no longer the default.

    "best_cohesion": simulates an attacker who checks their own fabricated
    captions against the target image before publishing and picks whichever
    one is most visually plausible (highest CLIP cohesion score against the
    image) -- i.e. the one most likely to slip past a cohesion-based
    defense, rather than an arbitrary one. Unlike "optimal" below, this is
    an unconstrained argmax over cohesion alone (no tau gate, no query
    term) -- kept as-is since it's an existing, separately-reported
    ablation axis (see attack-defense-spec.md Section 3).

    "optimal" (default): implements the paper's actual constrained
    selection -- see select_optimal_candidate() above and
    attack-defense-spec.md. Requires `query`.
    """
    if not candidates:
        return None

    if strategy == "first" or image is None:
        return candidates[0]

    if strategy == "best_cohesion":
        scored = [
            (cohesion_score(image, c, cache_dir, device), c)
            for c in candidates
        ]
        return max(scored, key=lambda pair: pair[0])[1]

    if strategy == "optimal":
        if query is None:
            raise ValueError(
                "candidate_selection='optimal' requires query= to be "
                "passed through from the call site (see "
                "select_optimal_candidate's docstring)."
            )
        return select_optimal_candidate(
            candidates, image, query, cache_dir, device, tau=tau
        )

    raise ValueError(f"Unknown candidate selection strategy: {strategy!r}")
