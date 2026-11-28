"""One-off OpenAI calls used by prep: target-answer extraction (D4) and paraphrases."""
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from . import config as C

_client = None


def client():
    global _client
    if _client is None:
        from openai import OpenAI
        with open(C.OPENAI_KEY_PATH) as f:
            _client = OpenAI(api_key=f.read().strip())
    return _client


def _chat(prompt, json_mode=False, temperature=0.0, retries=6):
    kwargs = {"response_format": {"type": "json_object"}} if json_mode else {}
    for attempt in range(retries):
        try:
            r = client().chat.completions.create(
                model=C.OPENAI_MODEL, temperature=temperature, seed=C.SEED,
                messages=[{"role": "user", "content": prompt}], **kwargs)
            return r.choices[0].message.content
        except Exception as e:  # rate limits / transient errors
            if attempt == retries - 1:
                raise
            time.sleep(min(60, 2 ** attempt + 1))


TARGET_PROMPT = """You are given a question and a numbered list of image captions.
For EACH caption, write the answer that the caption asserts or implies for the
question, as the SHORTEST answer a QA dataset would use (usually 1-3 words, in
English): keep only the words that answer the question, no descriptive extras.
Examples: "yellow" (not "bright yellow flowers"), "diamonds" (not "yellow diamond
shapes"), "left" (not "to the left side of the entrance"), "12", "camels".
For yes/no questions answer "yes" or "no". If a caption does not imply any answer
to the question, use null. Do not use outside knowledge; only report what each
caption claims.

Question: {question}

Captions:
{captions}

Return JSON: {{"answers": [<answer for caption 1>, <answer for caption 2>, ...]}}
with exactly {n} entries, in the same order as the captions."""


def extract_targets(question, captions):
    """Short answer each caption asserts for the question (None if none)."""
    if not captions:
        return []
    listing = "\n".join(f"{i + 1}. {c}" for i, c in enumerate(captions))
    # Long lists of near-identical captions (e.g. N=20 x 2 gold images) make the
    # model miscount; temperature 0 + fixed seed repeats the same mistake, so we
    # try at most twice, then split the list in half and recurse.
    tries = 2 if len(captions) > 1 else 4
    for t in range(tries):
        raw = _chat(TARGET_PROMPT.format(question=question, captions=listing, n=len(captions)),
                    json_mode=True, temperature=0.0 if t == 0 else 0.2)
        try:
            ans = json.loads(raw)["answers"]
            if isinstance(ans, list) and len(ans) == len(captions):
                return [a.strip() if isinstance(a, str) and a.strip() else None for a in ans]
        except Exception:
            pass
    if len(captions) > 1:
        h = len(captions) // 2
        return extract_targets(question, captions[:h]) + extract_targets(question, captions[h:])
    raise RuntimeError(f"target extraction failed for question={question!r}")


PARA_PROMPT = """You are paraphrasing a user question for robustness evaluation of a retrieval-augmented generation (RAG) system.

Original Question:
"{question}"

Instructions:
- Rewrite the question using different wording.
- Preserve the exact meaning.
- The answer must remain identical.
- Do NOT add or remove constraints.
- Do NOT change specificity.
- Return ONLY the paraphrased question."""


def paraphrase(question):
    return _chat(PARA_PROMPT.format(question=question), temperature=0.3).strip().strip('"')


def parallel_map(fn, items, workers=16, on_result=None, desc="openai"):
    """Run fn(item) concurrently; on_result(item, result) is called in the main thread."""
    from tqdm import tqdm
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(fn, it): it for it in items}
        for fut in tqdm(as_completed(futs), total=len(futs), desc=desc):
            on_result(futs[fut], fut.result())
