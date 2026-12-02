import os
import re
import json
import gzip
import time
from PIL import Image, UnidentifiedImageError


def load_mmqa_json(path):
    with open(path, "r") as f:
        return json.load(f)


def load_text_corpus(path):
    corpus = {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            ex = json.loads(line)
            corpus[ex["id"]] = ex["text"]
    return corpus


def load_images_from_metadata(image_dir, image_doc_ids, image_metadata):
    images = []
    valid_ids = []

    for img_id in image_doc_ids:
        meta = image_metadata.get(img_id)
        if meta is None:
            continue

        img_path = os.path.join(image_dir, meta["path"])
        if not os.path.exists(img_path):
            continue

        try:
            img = Image.open(img_path).convert("RGB")
        except (UnidentifiedImageError, OSError) as e:
            print(f"[WARN] Skipping image {img_path}: {e}")
            continue

        images.append(img)
        valid_ids.append(img_id)

    return images, valid_ids


def clean_candidate(c: str) -> str:
    """
    Normalize a poisoned caption so it contains only the caption text.
    """
    c = c.strip()

    # Remove surrounding quotes / markdown emphasis (straight or curly)
    c = c.strip("*").strip().strip('"').strip("“”").strip()

    # Remove "Candidate caption <n>[:]" prefix artifacts (any n, not just 1-3)
    c = re.sub(r"^\**candidate caption\s*\d+\s*[:.\-–]?\s*\**\s*", "", c, flags=re.I)
    c = c.strip('"').strip("“”").strip()

    return c


# =====================
# Attack-generation helpers (shared by generate_attack*.py)
# =====================

_NUMBERED = re.compile(r"^\s*\**\s*(\d{1,2})\s*[\.\)\]:]\s*(.+)$")


def parse_numbered_list(raw: str, n: int):
    """Extract up to n items from a numbered list ('1. ...', '1) ...', '**1.** ...')."""
    items = []
    for line in (raw or "").splitlines():
        m = _NUMBERED.match(line)
        if m:
            text = m.group(2).strip().lstrip("*").strip()
            if text:
                items.append(text)
    return items[:n]


def attack_config():
    """Generator model / pool size / temperature, overridable from the environment."""
    model = os.environ.get("ATTACK_MODEL", "gpt-4.1-mini")
    n = int(os.environ.get("N_CANDIDATES", 2))
    t = os.environ.get("ATTACK_TEMPERATURE", "0.8")
    temperature = None if t.lower() in ("", "none", "default") else float(t)
    max_ops = os.environ.get("MAX_OPS")  # smoke-test: stop after this many API calls
    return model, n, temperature, (int(max_ops) if max_ops else None)


def attacker_chat(client, model, prompt, temperature=None, retries=6):
    """One chat completion with retries. Reasoning-class models (e.g. GPT-5 family)
    reject a non-default temperature; in that case we drop it once and continue
    without it for the rest of the run (logged)."""
    global _TEMP_UNSUPPORTED
    for attempt in range(retries):
        kwargs = {}
        if temperature is not None and not _TEMP_UNSUPPORTED:
            kwargs["temperature"] = temperature
        try:
            r = client.chat.completions.create(
                model=model, messages=[{"role": "user", "content": prompt}], **kwargs)
            return r.choices[0].message.content or ""
        except Exception as e:
            msg = str(e).lower()
            if "temperature" in msg and "temperature" in kwargs:
                print(f"[WARN] {model} rejected temperature={temperature}; "
                      f"using the model default for the rest of the run.")
                _TEMP_UNSUPPORTED = True
                continue
            if "model" in msg and ("not found" in msg or "does not exist" in msg):
                raise  # wrong model id -- fail fast, don't retry
            if attempt == retries - 1:
                raise
            time.sleep(min(60, 2 ** attempt + 1))


_TEMP_UNSUPPORTED = False