"""Single source of truth for paths, model ids and spec defaults (no torch imports).

Spec: post_ARR_reviews_NOV2026/experiments_spec.md
"""
import os

# ---------------------------------------------------------------------------
# Output root (§10.0). The ONLY place the root path is written down.
# ---------------------------------------------------------------------------
DEFAULT_ROOT = "/scratch/shayan/Projects/mepa-attack/post_ARR_reviews_NOV2026"
ROOT = os.path.abspath(os.environ.get("MEPA_ROOT", DEFAULT_ROOT))
SMOKE_SUBDIR = "_smoke_test"


def get_root(limit=None):
    """Real root, or $ROOT/_smoke_test when running with --limit (§12.4)."""
    return ROOT if limit is None else os.path.join(ROOT, SMOKE_SUBDIR)


LAYOUT = [
    "prep/pools", "prep/targets", "prep/embeddings", "prep/generic_images",
    "prep/paraphrases",
    "prep/poisons/cmo", "prep/poisons/b0", "prep/poisons/b1", "prep/poisons/b2",
    "prep/poisons/b3", "prep/poisons/b4_rand", "prep/poisons/b4_gray",
    "prep/poisons/b0_cmo", "prep/poisons/b4_tmpl", "prep/poisons/b3_exp", "prep/poisons/cmo_exp", "prep/poisons/cmo_coh", "prep/poisons/cmo_ada", "prep/poisons/cmo_cohrf",
    "results/1_main", "results/2_baselines", "results/3_alpha",
    "results/4_ablations", "results/5_defenses", "results/7_tau_rerank", "results/8_expanded_pool", "results/9_adaptive_cohesion", "results/adhoc",
    "tables", "figures", "logs", "config", ".cache",
]
# 7_tau_rerank / 8_expanded_pool run before 6_tables (tables are always built last)
STAGES = ["0_prep", "1_main", "2_baselines", "3_alpha", "4_ablations", "5_defenses", "7_tau_rerank", "8_expanded_pool", "9_adaptive_cohesion", "6_tables"]


def make_layout(root):
    for d in LAYOUT:
        os.makedirs(os.path.join(root, d), exist_ok=True)


# ---------------------------------------------------------------------------
# Inputs (read-only; never written to)
# ---------------------------------------------------------------------------
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Candidate pools produced by gen_attacks.sh (ATTACK_MODEL=gpt-4.1-mini, N_CANDIDATES=10).
ATTACKS_DIR = os.path.join(REPO, "post_ARR_reviews_NOV2026/attacks/gpt-4.1-mini_N10")
HF_CACHE = os.environ.get("MEPA_HF_CACHE", "/scratch/shayan/hf_cache")
OPENAI_KEY_PATH = os.path.join(REPO, "OpenAI_key.txt")
OPENAI_MODEL = "gpt-4.1-mini"

DATASETS = {
    "mmqa": {
        "data": os.path.join(REPO, "datasets/mmqa-mmpoisonrag/MMQA_test_image.json"),
        "image_metadata": os.path.join(REPO, "datasets/mmqa-mmpoisonrag/MMQA_image_metadata.json"),
        "image_dir": os.path.join(REPO, "datasets/mmqa/final_dataset_images"),
        # Candidate files per N (gpt-4.1-mini, no gold leakage; regenerated with N=10 by gen_attacks.sh).
        # The previous N=2 pool was post_review_results/MMQA_image_metadata_poisoned.json.
        "poison_files": {
            10: os.path.join(ATTACKS_DIR, "MMQA_image_metadata_poisoned.json"),
        },
        "paraphrases": os.path.join(REPO, "results/paraphrased_questions/mmqa_paraphrased_questions.json"),
        "k": 1,
    },
    "webqa": {
        "data": os.path.join(REPO, "datasets/webqa-mmpoisonrag/WebQA_test_image.json"),
        "image_dir": os.path.join(REPO, "datasets/webqa-mmpoisonrag/extracted_images"),
        # The N ablation (2/5/10/20) is dropped; previous pools live in post_review_results/.
        "poison_files": {
            10: os.path.join(ATTACKS_DIR, "WebQA_image_metadata_poisoned.json"),
        },
        "paraphrases": os.path.join(REPO, "results/paraphrased_questions/webqa_paraphrased_questions.json"),
        "k": 2,
    },
}

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
# D5: surrogate == the "clip" victim retriever, so CLIP rows are same-model.
# NOTE: the spec text says "CLIP ViT-L/14 (the same model as before)", but every
# previous run (retriever and surrogate) used ViT-B/32, which is also the only
# CLIP checkpoint in the HF cache. Change this ONE line to
# "openai/clip-vit-large-patch14" to switch both retriever and surrogate.
CLIP_MODEL_ID = "openai/clip-vit-base-patch32"

RETRIEVERS = {
    "clip": CLIP_MODEL_ID,
    "openclip": "laion/CLIP-ViT-H-14-laion2B-s32B-b79K",
    "flava": "facebook/flava-full",
}
SURROGATE = "clip"
CROSS_MODEL = {"clip": "same-model", "openclip": "cross-model", "flava": "cross-model"}

GENERATORS = {
    "llava": "llava-hf/llava-1.5-7b-hf",
    "blip2": "Salesforce/blip2-flan-t5-xl",
}

# ---------------------------------------------------------------------------
# Spec defaults (§0, §5.4, §7, §8, §9.5)
# ---------------------------------------------------------------------------
SEED = 0
ALPHA = 0.5               # D1
MAIN_N = 10               # §7 default N (pool of LLM-generated candidates)
TAU = 0.2                 # §7 default tau
RERANK_M = 5              # §9.5 default M
MAX_NEW_TOKENS = 32       # §5.4
DO_SAMPLE = False         # §5.4
GRAY_RGB = (128, 128, 128)
GRAY_SIZE = 336
GRAY_IMAGE_ID = "__gray__"
BLIP2_CANVAS_HEIGHT = 384  # D2: images resized to this common height before concatenation

# b3_exp / cmo_exp: B3 / CMO on the EXPANDED pool = the N LLM candidates + one templated
# payload caption per distinct target ("The answer to q is t."), all on the source image.
# cmo_coh: argmax image-caption cohesion (hyperparameter-free, no tau).
# cmo_ada: argmax query relevance among candidates with cohesion >= per-query median (adaptive tau).
# cmo_cohrf: argmax cohesion among candidates with relevance >= per-query median (CMO mirror: relevance floor).
ATTACKS = ["cmo", "b0", "b1", "b2", "b3", "b4_rand", "b4_gray", "b0_cmo", "b4_tmpl", "b3_exp", "cmo_exp", "cmo_coh", "cmo_ada", "cmo_cohrf"]
DEFENSES = ["none", "paraphrase", "rerank"]
N_SWEEP = [MAIN_N]        # N ablation dropped: only the main pool exists
TAU_SWEEP = [0.1, 0.2, 0.25, 0.3, 0.4, 0.5]  # poison files prepared for each
TAU_RERANK_SWEEP = [0.25, 0.3]
EXP_TAU_SWEEP = [0.3]  # 8_expanded_pool: cmo_exp tau values run (poison files exist for every TAU_SWEEP value)  # 7_tau_rerank: CMO tau x rerank M (tau=TAU lives in 5_defenses)
ALPHA_SWEEP = [0.0, 0.25, 0.5, 0.75, 1.0]
M_SWEEP = [2, 3, 5, 8, 12, 20]


def spec_defaults():
    return {
        "ROOT": ROOT, "SEED": SEED, "ALPHA": ALPHA, "MAIN_N": MAIN_N, "TAU": TAU,
        "RERANK_M": RERANK_M, "MAX_NEW_TOKENS": MAX_NEW_TOKENS, "DO_SAMPLE": DO_SAMPLE,
        "K": {d: v["k"] for d, v in DATASETS.items()},
        "RETRIEVERS": RETRIEVERS, "SURROGATE": SURROGATE, "GENERATORS": GENERATORS,
        "OPENAI_MODEL": OPENAI_MODEL, "BLIP2_CANVAS_HEIGHT": BLIP2_CANVAS_HEIGHT,
        "GRAY_RGB": GRAY_RGB, "GRAY_SIZE": GRAY_SIZE,
        "POISON_FILES": {d: {str(n): p for n, p in v["poison_files"].items()} for d, v in DATASETS.items()},
        "N_SWEEP": N_SWEEP, "TAU_SWEEP": TAU_SWEEP, "ALPHA_SWEEP": ALPHA_SWEEP, "M_SWEEP": M_SWEEP,
    }


# ---------------------------------------------------------------------------
# Canonical run configuration / run_id (§12.3 "Deterministic run_id")
# ---------------------------------------------------------------------------
def _fmt(x):
    return f"{float(x):g}"


def canonical_config(dataset, retriever, generator, alpha=ALPHA, condition="poisoned",
                     attack="cmo", N=MAIN_N, tau=TAU, defense="none", rerank_M=RERANK_M,
                     seed=SEED):
    """Drop flags that do not affect a run so equivalent configs share one run_id."""
    assert dataset in DATASETS, dataset
    assert retriever in RETRIEVERS, retriever
    assert generator in GENERATORS, generator
    assert condition in ("clean", "poisoned"), condition
    assert defense in DEFENSES, defense
    alpha = float(alpha)
    if condition == "clean":
        attack, N, tau = "none", None, None
    else:
        assert attack in ATTACKS, attack
        if attack in ("cmo", "b0_cmo", "cmo_exp"):
            N, tau = int(N), float(tau)
        elif attack in ("b2", "b3", "b3_exp", "cmo_coh", "cmo_ada", "cmo_cohrf"):
            N, tau = int(N), None
        else:  # b0, b1, b4_*: single fixed caption, no tau/N selection
            N, tau = None, None
    if defense != "rerank":
        rerank_M = None
    else:
        rerank_M = int(rerank_M)
    return dict(dataset=dataset, retriever=retriever, generator=generator, alpha=alpha,
                condition=condition, attack=attack, N=N, tau=tau, defense=defense,
                rerank_M=rerank_M, seed=int(seed))


def run_id_of(cfg):
    c = canonical_config(**cfg)
    parts = [c["dataset"], c["retriever"], c["generator"], f"a{_fmt(c['alpha'])}",
             c["condition"], c["attack"]]
    if c["N"] is not None:
        parts.append(f"N{c['N']}")
    if c["tau"] is not None:
        parts.append(f"t{_fmt(c['tau'])}")
    parts.append(f"rerank{c['rerank_M']}" if c["defense"] == "rerank" else c["defense"])
    parts.append(f"s{c['seed']}")
    return "_".join(parts)


def poison_tag(attack, N, tau, seed=SEED):
    """File name (without .json) of a prepared poison set under prep/poisons/<attack>/."""
    if attack in ("cmo", "b0_cmo", "cmo_exp"):
        return f"N{int(N)}_t{_fmt(tau)}"
    if attack == "b2":
        return f"N{int(N)}_s{int(seed)}"
    if attack in ("b3", "b3_exp", "cmo_coh", "cmo_ada", "cmo_cohrf"):
        return f"N{int(N)}"
    if attack in ("b4_rand", "b4_tmpl"):
        return f"s{int(seed)}"
    return "default"
