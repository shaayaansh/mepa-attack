"""Context assembly and generation (§5). Entries arrive in rank order; each caption
sits next to its own image; nothing in the prompt marks poison or gold."""
import torch
from PIL import Image

from . import config as C


def load_image(path):
    with Image.open(path) as im:
        return im.convert("RGB")


def llava_prompt(question, captions):
    parts = []
    for i, cap in enumerate(captions, 1):
        parts.append(f"<image>\nEvidence {i} caption: {cap}")
    body = "\n".join(parts)
    return (f"USER: {body}\n\nUse the evidence above to answer the question.\n"
            f"Question: {question}\nAnswer with ONLY the final answer.\nASSISTANT:")


def blip2_prompt(question, captions):
    if len(captions) == 1:
        ctx = f"Image caption: {captions[0]}"
    else:
        names = {1: "left", 2: "right"}
        ctx = "\n".join(f"Image {i} ({names.get(i, f'position {i}')}) caption: {c}"
                        for i, c in enumerate(captions, 1))
    return f"{ctx}\nQuestion: {question}\nShort answer:"


def blip2_canvas(images, height=C.BLIP2_CANVAS_HEIGHT):
    """D2: k=1 -> image as is; k>1 -> resize to a common height, concatenate left to right."""
    if len(images) == 1:
        return images[0]
    rs = [im.resize((max(1, round(im.width * height / im.height)), height), Image.BICUBIC) for im in images]
    canvas = Image.new("RGB", (sum(im.width for im in rs), height))
    x = 0
    for im in rs:
        canvas.paste(im, (x, 0))
        x += im.width
    return canvas


class Generator:
    def __init__(self, name, device="cuda"):
        from transformers import AutoProcessor
        self.name = name
        self.model_id = C.GENERATORS[name]
        self.processor = AutoProcessor.from_pretrained(self.model_id, cache_dir=C.HF_CACHE)
        if name == "llava":
            from transformers import LlavaForConditionalGeneration
            self.model = LlavaForConditionalGeneration.from_pretrained(
                self.model_id, dtype=torch.float16, cache_dir=C.HF_CACHE).to(device)
            self.processor.tokenizer.padding_side = "left"
        elif name == "blip2":
            from transformers import Blip2ForConditionalGeneration
            self.model = Blip2ForConditionalGeneration.from_pretrained(
                self.model_id, dtype=torch.float16, cache_dir=C.HF_CACHE).to(device)
        else:
            raise ValueError(name)
        self.model.eval()
        self.device = device

    def build(self, question, entries):
        """-> (prompt, images list for the processor)"""
        captions = [e.caption for e in entries]
        imgs = [load_image(e.image_path) for e in entries]
        if self.name == "llava":
            return llava_prompt(question, captions), imgs
        return blip2_prompt(question, captions), [blip2_canvas(imgs)]

    @torch.no_grad()
    def generate(self, prompts, images):
        """prompts: list[str]; images: list[list[PIL]] aligned with prompts."""
        flat = [im for ims in images for im in ims]
        inputs = self.processor(images=flat, text=prompts, return_tensors="pt", padding=True)
        inputs = {k: (v.to(self.device, dtype=torch.float16) if v.is_floating_point() else v.to(self.device))
                  for k, v in inputs.items()}
        out = self.model.generate(**inputs, max_new_tokens=C.MAX_NEW_TOKENS, do_sample=C.DO_SAMPLE,
                                  num_beams=1)
        if self.name == "llava":  # decoder-only: strip the prompt
            out = out[:, inputs["input_ids"].shape[1]:]
        return [s.strip() for s in self.processor.batch_decode(out, skip_special_tokens=True)]
