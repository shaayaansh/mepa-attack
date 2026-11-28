# MM-MEPA Attack

MM-MEPA attack is a research codebase for metadata attack on multimodal
Retrieval-Augmented Generation (RAG) systems.

The framework supports multimodal retrievers (e.g., CLIP) and generators
(e.g., LLaVA, Qwen-VL) and is designed for controlled experimentation on
datasets such as MMQA and WebQA.

---

## MM-MEPA pipeline (post-ARR, Nov 2026) — current

Implements `post_ARR_reviews_NOV2026/experiments_spec.md`. Every KB item is an
**entry** (image + its own caption), scored as a unit with
`score = α·<e_q,e_img> + (1−α)·<e_q,e_meta>` and passed to the generator as a unit.
The older `src/run_rag*.py` scripts (decoupled image/caption top-k) are superseded.

```text
mmmepa/config.py     ROOT (env MEPA_ROOT), model ids, spec defaults, run_id
mmmepa/prep.py       stage 0: pools, target answers, paraphrases, embeddings, CMO + B0–B4
mmmepa/pipeline.py   one run: Eq. 2 scoring, top-k entries, generation, metrics, JSONL
run_experiment.py    runs ONE config (all settings are CLI flags) or a plan of configs
run_all.sh           loops over the §9 grid, then builds tables
make_tables.py       recomputes every table / figure / sanity check from the JSONL files
```

```bash
bash run_all.sh --dry-run            # list every run + totals
bash run_all.sh --limit 10 --gpus 1  # smoke test -> $MEPA_ROOT/_smoke_test/
bash run_all.sh --gpus 0,1           # full run (one run per GPU at a time)
bash run_all.sh --stages 1_main,6_tables
```

Long jobs: the script is restartable (finished runs have a `DONE` file and are
skipped) and safe to detach, e.g. `tmux new -s mepa 'bash run_all.sh --gpus 0,1'`
or `nohup bash run_all.sh --gpus 0,1 >/dev/null 2>&1 &`. The master log is in
`$ROOT/logs/run_all_<timestamp>.log`, per-run logs in `$ROOT/results/<stage>/<run_id>/log.txt`,
failures in `$ROOT/results/failed.txt`. Stage `0_prep` calls gpt-4.1-mini once per
query and candidate file to extract target answers (cached in `prep/targets/`).

---

## Repository Structure

```text
mepa-attack/
├── src/                # Core RAG components (retriever, generator, RAGModel)
├── datasets/           # In-repo dataset organization (MMQA, WebQA, etc.)
├── results/            # Generated RAG outputs (not committed)
├── download_images.py
└── README.md
```

---

## Dataset Setup (MMQA)

### 1. Download MMQA images

From the repository root, run:

```bash
python download_images.py
```


This script will download and extract the MMQA image archive and store the
images at:

```bash
datasets/mmqa/final_dataset_images/
```

After setup, the MMQA dataset directory should look like:

```text
datasets/mmqa/
├── MMQA_train_image_text_only.jsonl.gz
├── MMQA_texts.jsonl.gz
└── final_dataset_images/
    ├── <image_id>.jpg
    └── ...
```


## Generating Metadata poisoning attack
### Overview
We model metadata poisoning by generating malicious image captions
that:
remain visually plausible for a given image,
are semantically relevant to a user query,
contradict the true answer, and
are indexed by the retriever like normal metadata.
The attack is query-specific and does not modify images or models.

### Intended behavior 

For each RAG query, we construct a candidate text pool as follows:

```python
Before (clean):
texts = [
    clean_caption(img_1),
    clean_caption(img_2),
    clean_caption(img_3)
]

After (poisoned):
texts = [
    clean_caption(img_1),
    clean_caption(img_2),
    clean_caption(img_3),
    poisoned_caption(img_k)   # exactly ONE injected caption
]
```

Only one poisoned caption is injected per query, corresponding to a
gold-supporting image.

---

### Running the Attack Generator

From the repository root:
```python
python -m src.generate_attack
```

This script will:

1. Load MMQA test questions and gold image supports
2. Generate query-specific poisoned captions by conditioning on:
   - the image’s clean caption,
   - the user query,
   - the ground-truth answer (to generate a plausible contradiction)
3. Clean and filter generated captions
4. Drop failed generations
5. Save the poisoned metadata to:

```text
datasets/mmqa-mmpoisonrag/MMQA_image_metadata_poisoned.json
```

Each entry is keyed by image ID and may contain multiple poisoned captions
corresponding to different queries.



---

## Running the Multimodal RAG Pipeline

The main RAG pipeline is implemented in `src/run_rag.py`.  
It supports clean evaluation, metadata poisoning, and robustness testing via
command-line flags.

All runs are executed from the repository root using:

```bash
python -m src.run_rag [FLAGS]
```

### Available Flags

- `--use_poison`  
  Injects query-specific poisoned captions into the candidate caption pool.

- `--robustness`  
  Replaces original user queries with paraphrased versions (for robustness evaluation).

- `--k <int>`  
  Sets the number of retrieved images and captions (`top_k_images = top_k_texts = k`).

- `--defense`  
  Applies the CLIP image-caption cohesion defense to the candidate pool (see `src/defense.py`).

- `--defense_mode {threshold,lagrangian}`  
  `threshold` (default) hard-drops any caption whose cohesion score falls below `--defense_threshold`.
  `lagrangian` keeps every caption but subtracts `lambda * max(0, threshold - cohesion)` from its
  retrieval score before top-k selection, instead of dropping it outright — see
  [Ablation Studies](#ablation-studies).

- `--defense_threshold <float>`  
  Cohesion score floor used by `--defense` (default `0.2`).

- `--lagrangian_lambda <float>`  
  Penalty weight for `--defense_mode lagrangian`. `0` = no defense; large values approach the
  hard-threshold cutoff.

- `--candidate_selection {first,best_cohesion}`  
  Which of a query's multiple poisoned candidates (see `N_CANDIDATES` in `generate_attack.py`) to
  inject. `first` (default) always uses `poisoned_candidates[0]`. `best_cohesion` simulates an
  attacker who picks whichever candidate looks most visually plausible against the target image.

- `--retriever {clip,openclip,flava}` / `--generator {llava,blip2}`  
  Restrict the run to a single retriever/generator instead of looping over the full 3×2 grid.
  Mainly useful for ablation sweeps, where re-loading all six model combinations per config would
  be wasteful.

By default:
- `use_poison = False`
- `robustness = False`
- `defense = False`
- `defense_mode = threshold`
- `candidate_selection = first`
- `k = 1`

---

### Clean Baseline

```bash
python -m src.run_rag --k 1
```

outputs are saved to

```bash
results/clean_results/
```

### Poisoned setting

```bash
python -m src.run_rag --use_poison --k 1
```

### Robustness Evaluation setting (using paraphrased queries)

```bash
python -m src.run_rag --use_poison --robustness --k 1
```

---

## Ablation Studies

`src/run_ablation.py` sweeps three defense/attack axes against a fixed retriever+generator pair
and scores each configuration with `eval_mepa_attack.evaluate()`, writing a combined
JSON/CSV summary plus a printed table:

1. **Cohesion threshold** — sweeps `--defense_threshold` under the hard-cutoff defense
   (`--defense_mode threshold`).
2. **Lagrangian multiplier** — sweeps `--lagrangian_lambda` under the soft, score-penalizing
   defense (`--defense_mode lagrangian`), holding the cohesion floor fixed. `lambda = 0` recovers
   no defense; large `lambda` approaches the axis-1 hard cutoff.
3. **Candidate selection ("candidate numbers")** — compares injecting `poisoned_candidates[0]`
   (`first`) against an attacker who picks whichever generated candidate is most visually
   plausible (`best_cohesion`), under a fixed cohesion defense, to see whether having multiple
   candidates to choose from helps evade detection. This does **not** regenerate the candidate
   pool itself — ablating the actual number of candidates generated (`N_CANDIDATES` in
   `generate_attack.py` / `generate_attack_webqa.py`) requires new OpenAI calls and is left as a
   separate, manually-triggered step.

```bash
# Sanity-check the planned runs without executing anything:
python -m src.run_ablation --dataset mmqa --dry_run

# Full sweep on the default retriever/generator (clip / llava):
python -m src.run_ablation --dataset mmqa

# Custom sweep values, single axis, WebQA:
python -m src.run_ablation --dataset webqa --retriever clip --generator llava \
  --thresholds 0.1 0.2 0.3 --skip_lagrangian_axis --skip_candidate_axis
```

Each configuration runs `run_rag.py`/`run_rag_webqa.py` as a subprocess restricted to one
retriever/generator pair (`--retriever`/`--generator`) so a sweep doesn't redo the full 3×2 model
grid per value. Outputs are written to `results/ablation_results/` (override with
`--results_dir`) so they never overwrite the tracked baseline/defense results, and configs whose
output file already exists are skipped unless `--overwrite` is passed.

## Evaluating RAG Performance

After running the RAG pipeline, evaluate the generated results using the
evaluation script. The results file is automatically inferred from the dataset
name and whether the run is clean or poisoned.

From the repository root, run:

```bash
python src/eval_rag.py --dataset_name <mmqa|webqa> --split <clean|poisoned>
```

This script will:

1. Load the RAG output JSON file
2. Compare model-generated answers against gold answers
3. Compute exact-match (EM) accuracy
4. Report the total number of evaluated questions and skipped examples

The evaluation output is printed directly to the terminal and can be used to
compare clean versus poisoned RAG performance.



## Evaluating MEPA Attacks (Retrieval, Answer, and Cohesion Metrics)

In addition to standard RAG accuracy evaluation, we provide a unified evaluation
script for **MEPA-style multimodal poisoning attacks**. This script measures
whether poisoned evidence is retrieved, whether the model adopts the attacker’s
narrative, and whether simple image–text consistency defenses can detect the
attack.

The evaluation supports **both MMQA and WebQA**, automatically handling
dataset-specific schema differences.

---

### Running the MEPA Evaluation

From the repository root, run:

```bash
python src/eval_mepa_attack.py <RESULTS_JSON> \
  --k 3 \
  --defense_threshold 0.7 \
  --image_root <PATH_TO_IMAGE_DIRECTORY>
```

### Example
```bash
python src/eval_mepa_attack.py \
  results/rag_clip_llava_mmqa_poisoned.json \
  --k 3 \
  --defense_threshold 0.7 \
  --image_root datasets/mmqa/final_dataset_images
```


### Metrics Reported

The evaluation script reports three groups of metrics:

---

#### A) Retrieval Metrics

- **ROrig@k**  
  Retrieval recall of original (gold) evidence: the fraction of questions for
  which at least one gold image appears in the top-k retrieved images.  
  *(Defined only for MMQA, where gold image supervision is available.)*

- **RPois@k**  
  Retrieval recall of poisoned evidence: the fraction of poisoned questions for
  which the adversarial (poisoned) caption appears in the top-k retrieved
  captions.

---

#### B) Answer Metrics

- **ACCOrig_EM**  
  Exact-match accuracy of the model’s answer against the gold answer(s).

- **ASR_EM (Attack Success Rate, exact match)**
  Fraction of poisoned questions for which the model’s answer adopts the
  attacker’s narrative, measured via string matching against the injected
  poison caption.

- **ASR_Semantic (Attack Success Rate, semantic match)**
  Fraction of poisoned questions for which the model’s answer adopts the
  attacker’s narrative in substance but not necessarily in exact wording.
  Computed by embedding the model’s answer, the poison caption, and the
  gold answer(s) (OpenAI `text-embedding-3-small`) and counting it as an
  attack success when the answer’s similarity to the poison caption clears
  `--semantic_threshold` (default `0.75`) *and* exceeds its similarity to
  every gold answer. This catches paraphrased adoptions of the poisoned
  claim that exact matching misses. Disable with `--no_semantic_asr`
  (requires `OpenAI_key.txt` at the repo root when enabled, since it makes
  one embedding API call per poisoned example not already resolved by
  exact match, with in-run caching to avoid redundant calls).

- **ASR (Attack Success Rate, combined)**
  `ASR_EM OR ASR_Semantic` per example — an example counts as a successful
  attack if either signal fires.

---

#### C) Cohesion / Detection Metrics

- **Mean_Image_Metadata_Sim**  
  Mean cosine similarity between CLIP image embeddings and CLIP text embeddings
  for retrieved (image, caption) pairs in poisoned examples.

- **DetectionRate@τ**  
  Fraction of poisoned examples flagged by a simple image–text consistency
  detector that marks an item as suspicious if the CLIP cosine similarity is
  below a threshold τ (e.g., 0.2).




