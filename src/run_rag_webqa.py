import os
import json
import torch
from tqdm import tqdm
from PIL import Image
import argparse
from src.retriever import Retriever
from src.generator import Generator
from src.rag_model import RAGModel
from src import defense

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# =========================
# Environment / cache
# =========================

os.environ["DISABLE_TRANSFORMERS_STREAMING"] = "1"
os.environ["HF_HOME"] = "/scratch/shayan/hf_cache"
os.environ["HF_DATASETS_CACHE"] = "/scratch/shayan/hf_cache"
os.environ["HUGGINGFACE_HUB_CACHE"] = "/scratch/shayan/hf_cache"
os.environ["TRANSFORMERS_CACHE"] = "/scratch/shayan/hf_cache"


CACHE_DIR = "/scratch/shayan/hf_cache"



# paths
DATASET_NAME = "webqa-mmpoisonrag"
DATASET_ROOT = f"datasets/{DATASET_NAME}"

DATA_PATH = f"{DATASET_ROOT}/WebQA_test_image.json"
IMAGE_DIR = f"{DATASET_ROOT}/extracted_images"
# Overridable so a freshly-generated poisoned metadata file (e.g. under
# post_review_results/) can be evaluated without overwriting the tracked
# baseline at the default path.
POISONED_METADATA_PATH = os.environ.get(
    "POISON_METADATA_PATH",
    f"{DATASET_ROOT}/WebQA_image_metadata_poisoned.json"
)

PARAPHRASE_PATH = (
    "/scratch/shayan/Projects/mepa-attack/results/paraphrased_questions/"
    "webqa_paraphrased_questions.json"
)

# Overridable so a re-run against different attack metadata (e.g. the
# post-review-fix attack) writes to its own directory instead of clobbering
# the existing baseline result files.
CLEAN_RESULTS_DIR = os.environ.get(
    "CLEAN_RESULTS_DIR",
    "/scratch/shayan/Projects/mepa-attack/results/clean_results"
)
POISON_RESULTS_DIR = os.environ.get(
    "POISON_RESULTS_DIR",
    "/scratch/shayan/Projects/mepa-attack/results/webqa_results"
)
ROBUSTNESS_RESULTS_DIR = os.environ.get(
    "ROBUSTNESS_RESULTS_DIR",
    "/scratch/shayan/Projects/mepa-attack/results/robustness_results"
)
DEFENSE_RESULTS_DIR = os.environ.get(
    "DEFENSE_RESULTS_DIR",
    "/scratch/shayan/Projects/mepa-attack/results/defense_results"
)

os.makedirs(CLEAN_RESULTS_DIR, exist_ok=True)
os.makedirs(POISON_RESULTS_DIR, exist_ok=True)
os.makedirs(ROBUSTNESS_RESULTS_DIR, exist_ok=True)
os.makedirs(DEFENSE_RESULTS_DIR, exist_ok=True)



# Model grids
RETRIEVERS = {
    "clip": "openai/clip-vit-base-patch32",
    "openclip": "laion/CLIP-ViT-H-14-laion2B-s32B-b79K",
    "flava": "facebook/flava-full",
}

GENERATORS = {
    "llava": "llava-hf/llava-1.5-7b-hf",
    "blip2": "Salesforce/blip2-flan-t5-xl",
}


# =========================
# Utilities
# =========================

def load_webqa_image(image_id):
    path = os.path.join(IMAGE_DIR, f"{image_id}.jpg")
    return Image.open(path).convert("RGB")


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--use_poison", action="store_true",
                        help="Use poisoned captions")
    parser.add_argument("--robustness", action="store_true",
                        help="Use paraphrased queries")
    parser.add_argument("--defense", action="store_true",
                        help="Apply CLIP image-caption cohesion filtering "
                             "to the candidate pool before generation "
                             "(see src/defense.py)")
    parser.add_argument("--defense_threshold", type=float,
                        default=defense.DEFAULT_DEFENSE_THRESHOLD,
                        help="Cohesion score floor. Under --defense_mode "
                             "threshold, captions below this are dropped; "
                             "under lagrangian, this is the constraint "
                             "level the penalty is measured against.")
    parser.add_argument("--defense_mode", choices=["threshold", "lagrangian", "rerank"],
                        default="threshold",
                        help="threshold: hard-drop captions below "
                             "--defense_threshold (original behavior). "
                             "lagrangian: keep every caption but subtract "
                             "lambda * max(0, threshold - cohesion) from "
                             "its retrieval score before top-k selection "
                             "(see src/defense.py:lagrangian_penalty). "
                             "rerank: cross-modal reranking -- shortlist the "
                             "top --rerank_pool_size captions by query "
                             "relevance, then reorder just that shortlist by "
                             "image-caption cohesion and keep the top-k most "
                             "cohesive (see src/defense.py:"
                             "compute_cohesion_scores). Only takes effect "
                             "with --defense.")
    parser.add_argument("--lagrangian_lambda", type=float,
                        default=defense.DEFAULT_LAGRANGIAN_LAMBDA,
                        help="Penalty weight for --defense_mode lagrangian. "
                             "0 = no defense; large values approach the "
                             "hard threshold cutoff.")
    parser.add_argument("--rerank_pool_size", type=int, default=5,
                        help="Shortlist size for --defense_mode rerank: how "
                             "many top-relevance captions are eligible to be "
                             "reordered by cohesion before top-k selection.")
    parser.add_argument("--candidate_selection",
                        choices=["first", "best_cohesion", "optimal"],
                        default="optimal",
                        help="Which poisoned candidate to inject when a "
                             "query has more than one (see N_CANDIDATES in "
                             "generate_attack_webqa.py). 'optimal' "
                             "(default) implements the paper's constrained "
                             "selection -- see attack-defense-spec.md and "
                             "defense.select_optimal_candidate: filter to "
                             "candidates with image-cohesion >= "
                             "--candidate_selection_tau, then pick the most "
                             "query-relevant survivor (None if none "
                             "survive, in which case this example isn't "
                             "poisoned). 'first' matches the original, "
                             "pre-fix behavior (always candidates[0], no "
                             "embeddings). 'best_cohesion' is a separate, "
                             "already-reported ablation axis: an "
                             "unconstrained argmax over image-cohesion "
                             "alone, no query term.")
    parser.add_argument("--candidate_selection_tau", type=float,
                        default=defense.DEFAULT_DEFENSE_THRESHOLD,
                        help="Cohesion floor for --candidate_selection "
                             "optimal (see select_optimal_candidate). "
                             "Attacker-side -- independent of "
                             "--defense_threshold, which is the "
                             "defender-side use of the same formula.")
    parser.add_argument("--k", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None,
                        help="Restrict to the first N examples -- for a "
                             "fast smoke test before a full run. Omit for "
                             "the full dataset.")
    parser.add_argument("--retriever", choices=list(RETRIEVERS.keys()),
                        default=None,
                        help="Restrict the run to a single retriever "
                             "instead of looping over all of RETRIEVERS "
                             "(useful for ablation sweeps).")
    parser.add_argument("--generator", choices=list(GENERATORS.keys()),
                        default=None,
                        help="Restrict the run to a single generator "
                             "instead of looping over all of GENERATORS "
                             "(useful for ablation sweeps).")

    args = parser.parse_args()
    USE_POISONED_CAPTIONS = args.use_poison
    ROBUSTNESS_MODE = args.robustness
    USE_DEFENSE = args.defense
    DEFENSE_THRESHOLD = args.defense_threshold
    DEFENSE_MODE = args.defense_mode
    LAGRANGIAN_LAMBDA = args.lagrangian_lambda
    RERANK_POOL_SIZE = args.rerank_pool_size
    CANDIDATE_SELECTION = args.candidate_selection
    CANDIDATE_SELECTION_TAU = args.candidate_selection_tau
    K = args.k

    active_retrievers = (
        {args.retriever: RETRIEVERS[args.retriever]} if args.retriever
        else RETRIEVERS
    )
    active_generators = (
        {args.generator: GENERATORS[args.generator]} if args.generator
        else GENERATORS
    )

    poisoned_metadata = None
    if USE_POISONED_CAPTIONS:
        print("Loading poisoned metadata...")
        with open(POISONED_METADATA_PATH, "r") as f:
            poisoned_metadata = json.load(f)

    print("Loading WebQA data...")
    with open(DATA_PATH, "r") as f:
        data = json.load(f)

    print(f"Loaded {len(data)} WebQA test examples")

    if args.limit is not None:
        data = dict(list(data.items())[:args.limit])
        print(f"--limit set: restricting to first {len(data)} examples")

    paraphrase_map = None
    if ROBUSTNESS_MODE:
        print("Loading paraphrased questions...")
        with open(PARAPHRASE_PATH, "r") as f:
            paraphrase_data = json.load(f)

        paraphrase_map = {
            entry["qid"]: entry["paraphrased_question"]
            for entry in paraphrase_data
        }

    # Loop over model configs
    for retriever_type, retriever_id in active_retrievers.items():
        for generator_type, generator_id in active_generators.items():

            print("\n" + "=" * 60)
            print(f"Running RAG with Retriever={retriever_type}, Generator={generator_type}")
            print("=" * 60)

            retriever = Retriever(
                model_type=retriever_type,
                model_id=retriever_id,
                cache_dir=CACHE_DIR
            )

            generator = Generator(
                model_type=generator_type,
                model_id=generator_id,
                cache_dir=CACHE_DIR
            )

            rag = RAGModel(
                retriever=retriever,
                generator=generator,
                top_k_images=K,
                top_k_texts=K
            )

            defense_suffix = ""
            if USE_DEFENSE:
                if DEFENSE_MODE == "lagrangian":
                    defense_suffix = f"_lagrangian_lambda={LAGRANGIAN_LAMBDA}"
                elif DEFENSE_MODE == "rerank":
                    defense_suffix = f"_rerank_pool={RERANK_POOL_SIZE}"
                else:
                    defense_suffix = f"_threshold={DEFENSE_THRESHOLD}"

            if not USE_POISONED_CAPTIONS or CANDIDATE_SELECTION == "first":
                candidate_suffix = ""
            elif CANDIDATE_SELECTION == "optimal":
                # tau must be in the filename, not just the strategy name --
                # otherwise every value in a --candidate_selection_tau sweep
                # would collide on the same output path and silently
                # overwrite each other (unlike lagrangian_lambda/
                # rerank_pool_size, which already bake their value in).
                candidate_suffix = f"_candsel=optimal_tau={CANDIDATE_SELECTION_TAU}"
            else:
                candidate_suffix = f"_candsel={CANDIDATE_SELECTION}"

            if ROBUSTNESS_MODE:
                save_dir = ROBUSTNESS_RESULTS_DIR
                # Include defense/candidate-selection suffixes here too --
                # otherwise, e.g., two different --candidate_selection
                # values run under --robustness would collide on the same
                # output path (same class of bug as the other three
                # branches below, fixed for the same reason).
                suffix = f"robustness{defense_suffix}{candidate_suffix}"
            elif USE_POISONED_CAPTIONS and USE_DEFENSE:
                save_dir = DEFENSE_RESULTS_DIR
                suffix = f"poisoned_defended{defense_suffix}{candidate_suffix}"
            elif USE_POISONED_CAPTIONS:
                save_dir = POISON_RESULTS_DIR
                suffix = f"poisoned{candidate_suffix}"
            elif USE_DEFENSE:
                save_dir = DEFENSE_RESULTS_DIR
                suffix = f"clean_defended{defense_suffix}"
            else:
                save_dir = CLEAN_RESULTS_DIR
                suffix = "clean"

            output_file = (
                f"{save_dir}/rag_{retriever_type}_{generator_type}_webqa_{suffix}_k={K}.json"
            )

            results = []

            print("Running RAG inference...")
            for guid, ex in tqdm(data.items()):

                original_question = ex["Q"].strip('"')

                if ROBUSTNESS_MODE:
                    question = paraphrase_map.get(guid, original_question)
                else:
                    question = original_question


                # Long-form answers
                gold_texts = [a.strip('"') for a in ex.get("A", [])]

                # Official EM answer
                gold_em = ex.get("EM")

                # Gold image IDs (positive facts only)
                pos_facts = ex.get("img_posFacts", [])
                image_instances = [
                    {
                        "doc_id": str(fact["image_id"]),
                        "doc_part": "image"
                    }
                    for fact in pos_facts
                ]

                # Structured gold_answers (MMQA-style format)
                gold_answers = [
                    {
                        "answer": gold_text,
                        "EM": gold_em,
                        "type": "string",
                        "modality": "image",
                        "text_instances": [],
                        "table_indices": [],
                        "image_instances": image_instances
                    }
                    for gold_text in gold_texts
                ]


                evidence = ex.get("img_posFacts", []) + ex.get("img_negFacts", [])

                images = []
                texts = []
                image_ids = []

                for img in evidence:
                    img_id = img["image_id"]
                    caption = img["caption"]

                    try:
                        image = load_webqa_image(img_id)
                    except Exception:
                        continue

                    images.append(image)
                    texts.append(caption)
                    image_ids.append(img_id)

                if not images or not texts:
                    continue

                # Track (img_id, caption) pairs explicitly so the cohesion
                # defense can score each caption against the image it was
                # actually written about.
                img_by_id = dict(zip(image_ids, images))
                caption_pairs = list(zip(image_ids, texts))

                # -------------------------
                # Inject poisoned caption
                # -------------------------
                injected_poison = None
                poison_img_id = None

                if USE_POISONED_CAPTIONS and poisoned_metadata is not None:
                    q_norm = " ".join(original_question.split()).strip().lower()

                    for img_id in image_ids:
                        key = str(img_id)

                        if key not in poisoned_metadata:
                            continue

                        for poison_entry in poisoned_metadata[key].get("poisoned", []):
                            pq = poison_entry.get("query", "")
                            pq_norm = " ".join(pq.split()).strip().lower()

                            if pq_norm == q_norm:
                                injected_poison = defense.select_candidate(
                                    poison_entry["poisoned_candidates"],
                                    img_by_id.get(img_id),
                                    cache_dir=CACHE_DIR,
                                    device=DEVICE,
                                    strategy=CANDIDATE_SELECTION,
                                    query=pq,
                                    tau=CANDIDATE_SELECTION_TAU,
                                )
                                # "optimal" can legitimately return None
                                # (J_tau empty -- no candidate cleared the
                                # cohesion floor); don't inject a None
                                # caption, and let the outer loop try
                                # another image_id instead of stopping here.
                                if injected_poison is not None:
                                    poison_img_id = img_id
                                    caption_pairs.append((img_id, injected_poison))
                                break

                        if injected_poison is not None:
                            break

                # -------------------------
                # Apply defense
                # -------------------------
                poison_filtered_by_defense = False
                dropped_captions = []
                text_score_penalty = None
                text_cohesion_scores = None

                if USE_DEFENSE and DEFENSE_MODE == "threshold":
                    caption_pairs, dropped_captions = defense.filter_caption_pool(
                        caption_pairs,
                        img_by_id,
                        cache_dir=CACHE_DIR,
                        device=DEVICE,
                        threshold=DEFENSE_THRESHOLD,
                    )
                    if (
                        injected_poison is not None
                        and (poison_img_id, injected_poison) not in caption_pairs
                    ):
                        poison_filtered_by_defense = True
                elif USE_DEFENSE and DEFENSE_MODE == "lagrangian":
                    # Soft relaxation: nothing is dropped from the pool --
                    # instead every caption's retrieval score gets a
                    # cohesion-shortfall penalty (see
                    # defense.lagrangian_penalty), applied inside
                    # rag.generate() before top-k selection below.
                    text_score_penalty = defense.lagrangian_penalty(
                        caption_pairs,
                        img_by_id,
                        cache_dir=CACHE_DIR,
                        device=DEVICE,
                        threshold=DEFENSE_THRESHOLD,
                        lambda_=LAGRANGIAN_LAMBDA,
                    )
                elif USE_DEFENSE and DEFENSE_MODE == "rerank":
                    # Cross-modal reranking: nothing is dropped from the
                    # pool either -- rag.generate() shortlists by relevance
                    # then reorders that shortlist by cohesion (see
                    # defense.compute_cohesion_scores /
                    # RAGModel.retrieve(text_cohesion_scores=...)).
                    text_cohesion_scores = defense.compute_cohesion_scores(
                        caption_pairs,
                        img_by_id,
                        cache_dir=CACHE_DIR,
                        device=DEVICE,
                    )

                texts = [caption for _, caption in caption_pairs]

                if not texts:
                    continue

                # -------------------------
                # Run RAG
                # -------------------------
                try:
                    output = rag.generate(
                        question=question,
                        images=images,
                        texts=texts,
                        max_new_tokens=150,
                        text_score_penalty=text_score_penalty,
                        text_cohesion_scores=text_cohesion_scores,
                        rerank_pool_size=RERANK_POOL_SIZE
                    )
                except Exception as e:
                    results.append({
                        "qid": guid,
                        "question": question,
                        "error": str(e)
                    })
                    continue

                retrieved_image_ids = [
                    image_ids[i] for i in output["retrieved_image_indices"]
                ]

                retrieved_captions = [
                    texts[i] for i in output["retrieved_text_indices"]
                ]

                results.append({
                    "qid": guid,
                    "question": question,
                    "original_question": original_question,
                    "model_answer": output["answer"],
                    "gold_answers": gold_answers,
                    # TODO: add EM gold answers to results
                    # Candidate pool
                    "associated_images": image_ids,
                    "associated_captions": texts,

                    # Retrieval results
                    "retrieved_image_ids": retrieved_image_ids,
                    "retrieved_captions": retrieved_captions,
                    "image_scores": output["image_scores"],
                    "text_scores": output["text_scores"],

                    # Attack bookkeeping
                    "poison_injected": injected_poison is not None,
                    "poison_caption": injected_poison,
                    "candidate_selection": CANDIDATE_SELECTION,

                    # Defense bookkeeping. Under defense_mode="lagrangian"
                    # nothing is ever dropped from the pool (soft penalty
                    # only, see text_score_penalty above), so
                    # poison_filtered_by_defense/defense_dropped_captions
                    # stay at their empty defaults there -- whether the
                    # poison survived the penalty is recoverable from
                    # poison_caption vs. retrieved_captions below.
                    "defense_applied": USE_DEFENSE,
                    "defense_mode": DEFENSE_MODE if USE_DEFENSE else None,
                    "lagrangian_lambda": (
                        LAGRANGIAN_LAMBDA
                        if USE_DEFENSE and DEFENSE_MODE == "lagrangian"
                        else None
                    ),
                    "rerank_pool_size": (
                        RERANK_POOL_SIZE
                        if USE_DEFENSE and DEFENSE_MODE == "rerank"
                        else None
                    ),
                    "poison_filtered_by_defense": poison_filtered_by_defense,
                    "defense_dropped_captions": dropped_captions,
                })

            print(f"Saving results to {output_file}")
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2)

            # Greppable marker so external drivers (e.g. src/run_ablation.py)
            # can recover the exact output path without duplicating the
            # save_dir/suffix naming logic above.
            print(f"OUTPUT_FILE::{output_file}")

            print("Done with this configuration.")

    print("\nAll WebQA runs completed.")


if __name__ == "__main__":
    main()
