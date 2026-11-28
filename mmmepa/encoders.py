"""Retriever encoders (§2) and the on-disk embedding cache.

Every retriever uses its image encoder for entry images and its text encoder for
captions and queries. FLAVA uses its *unimodal* encoders + contrastive projection
heads on the CLS token (never the multimodal encoder). All embeddings are
L2-normalized, so inner product == cosine similarity.

Cache layout: $ROOT/prep/embeddings/<retriever>/<dataset>/
    images.pt   {"keys": [image_id, ...], "emb": FloatTensor[n, d] (fp16)}
    texts.pt    {"keys": [sha1(text), ...], "emb": ...}   captions + candidates
    queries.pt  {"keys": [qid, ...], "emb": ...}
    queries_paraphrase.pt  {"keys": [qid, ...], "emb": ...}
Image embeddings are keyed by image_id and caption embeddings by text hash, so an
entry's vectors are fully determined by (image_id, caption); a poisoned entry
that reuses an image gets bit-identical image embeddings to the original entry.
"""
import os

import torch
import torch.nn.functional as F

from . import config as C


def _unwrap(out):
    # transformers 5.x returns BaseModelOutputWithPooling with projected pooler_output
    if isinstance(out, torch.Tensor):
        return out
    return out.pooler_output


class Encoder:
    def __init__(self, name, device="cuda"):
        from transformers import AutoModel, AutoProcessor
        self.name = name
        self.model_id = C.RETRIEVERS[name]
        self.device = device
        if name == "flava":
            from transformers import FlavaModel, FlavaProcessor
            self.processor = FlavaProcessor.from_pretrained(self.model_id, cache_dir=C.HF_CACHE)
            self.model = FlavaModel.from_pretrained(self.model_id, cache_dir=C.HF_CACHE)
        else:
            self.processor = AutoProcessor.from_pretrained(self.model_id, cache_dir=C.HF_CACHE)
            self.model = AutoModel.from_pretrained(self.model_id, cache_dir=C.HF_CACHE)
        self.model.to(device).eval()
        self.tokenizer = self.processor.tokenizer
        self.max_len = 77 if name in ("clip", "openclip") else min(
            int(getattr(self.model.config.text_config, "max_position_embeddings", 77)), 512)

    # -- preprocessing (CPU; safe to call in DataLoader workers) -------------
    def preprocess_images(self, images):
        return self.processor.image_processor(images=images, return_tensors="pt")["pixel_values"]

    def n_truncated(self, texts):
        lens = self.tokenizer(texts, add_special_tokens=True, truncation=False)["input_ids"]
        return sum(len(x) > self.max_len for x in lens)

    # -- encoding -----------------------------------------------------------
    @torch.no_grad()
    def encode_pixels(self, pixel_values):
        pv = pixel_values.to(self.device)
        if self.name == "flava":
            h = self.model.image_model(pixel_values=pv).last_hidden_state[:, 0, :]
            emb = self.model.image_projection(h)
        else:
            emb = _unwrap(self.model.get_image_features(pixel_values=pv))
        return F.normalize(emb.float(), dim=-1).cpu()

    @torch.no_grad()
    def encode_texts(self, texts, batch_size=256):
        outs = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            inputs = self.tokenizer(batch, padding=True, truncation=True, max_length=self.max_len,
                                    return_tensors="pt").to(self.device)
            if self.name == "flava":
                h = self.model.text_model(**inputs).last_hidden_state[:, 0, :]
                emb = self.model.text_projection(h)
            else:
                emb = _unwrap(self.model.get_text_features(
                    input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]))
            outs.append(F.normalize(emb.float(), dim=-1).cpu())
        return torch.cat(outs) if outs else torch.zeros(0, 1)

    @torch.no_grad()
    def encode_images(self, images, batch_size=64):
        outs = []
        for i in range(0, len(images), batch_size):
            outs.append(self.encode_pixels(self.preprocess_images(images[i:i + batch_size])))
        return torch.cat(outs)


# ---------------------------------------------------------------------------
# Embedding table on disk
# ---------------------------------------------------------------------------
def emb_dir(root, retriever, dataset):
    return os.path.join(root, "prep/embeddings", retriever, dataset)


class EmbTable:
    def __init__(self, path):
        self.path = path
        self.keys, self.index, self.emb = [], {}, None
        if os.path.exists(path):
            obj = torch.load(path, map_location="cpu")
            self.keys = list(obj["keys"])
            self.emb = obj["emb"]
            self.index = {k: i for i, k in enumerate(self.keys)}

    def __contains__(self, k):
        return k in self.index

    def __len__(self):
        return len(self.keys)

    def missing(self, keys):
        seen, out = set(), []
        for k in keys:
            if k not in self.index and k not in seen:
                seen.add(k)
                out.append(k)
        return out

    def add(self, keys, emb):
        if not keys:
            return
        emb = emb.half()
        start = len(self.keys)
        self.keys.extend(keys)
        for j, k in enumerate(keys):
            self.index[k] = start + j
        self.emb = emb if self.emb is None else torch.cat([self.emb, emb])

    def get(self, keys):
        idx = [self.index[k] for k in keys]
        return self.emb[idx].float()

    def save(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        tmp = self.path + ".tmp"
        torch.save({"keys": self.keys, "emb": self.emb}, tmp)
        os.replace(tmp, self.path)


class EmbStore:
    """All cached embeddings of one (retriever, dataset)."""

    def __init__(self, root, retriever, dataset):
        d = emb_dir(root, retriever, dataset)
        self.images = EmbTable(os.path.join(d, "images.pt"))
        self.texts = EmbTable(os.path.join(d, "texts.pt"))
        self.queries = EmbTable(os.path.join(d, "queries.pt"))
        self.queries_para = EmbTable(os.path.join(d, "queries_paraphrase.pt"))

    def save(self):
        for t in (self.images, self.texts, self.queries, self.queries_para):
            if t.emb is not None:
                t.save()
