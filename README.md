# MM-MEPA Attack

MM-MEPA is a research codebase for metadata poisoning attacks on multimodal
Retrieval-Augmented Generation (RAG) systems. An attacker rewrites the caption
(metadata) of one gold image for a query, without touching images or models, so
that the poisoned entry is retrieved and the generator outputs a wrong target answer.

Retrievers: CLIP ViT-B/32 (also the attacker's surrogate), OpenCLIP ViT-H/14, FLAVA.
Generators: LLaVA-1.5-7B, BLIP-2 Flan-T5-XL. Datasets: MMQA (k=1), WebQA (k=2).

The experiment spec is `post_ARR_reviews_NOV2026/experiments_spec.md`.

---

## Repository structure

```text
mepa-attack/
├── mmmepa/
│   ├── config.py        ROOT (env MEPA_ROOT), dataset paths, model ids, spec defaults, run_id
│   ├── data.py          Entry data model, raw dataset loading, per-query pools
│   ├── encoders.py      retriever encoders + cached embedding stores
│   ├── generators.py    prompt / context assembly and generation (LLaVA, BLIP-2)
│   ├── llm.py           gpt-4.1-mini calls (target extraction, paraphrases)
│   ├── metrics.py       answer normalization, ACC / ASR / target match
│   ├── prep.py          stage 0: pools, targets, paraphrases, embeddings, CMO + B0–B4
│   └── pipeline.py      one run: Eq. 2 scoring, top-k entries, generation, metrics, JSONL
├── src/                 poison caption candidate generation (runs before stage 0)
│   ├── generate_attack.py        MMQA
│   ├── generate_attack_webqa.py  WebQA
│   └── utils.py                  clean_candidate()
├── run_experiment.py    runs ONE config (all settings are CLI flags) or a plan of configs
├── run_all.sh           loops over the full experiment grid, then builds tables
├── make_tables.py       recomputes every table / figure / sanity check from the JSONL files
├── download_images.py   downloads MMQA images
├── datasets/            MMQA / WebQA inputs (MMPoisonRAG splits)
└── post_review_results/ poison caption candidate files read by stage 0
```

`OpenAI_key.txt` at the repo root is required by `src/generate_attack*.py` and by stage
`0_prep` (it is not committed).

---

## Setup

### MMQA images

```bash
python download_images.py     # -> datasets/mmqa/final_dataset_images/
```

### WebQA images

Images are expected at `datasets/webqa-mmpoisonrag/extracted_images/<image_id>.jpg`.

### Dataset files used

| Dataset | Files |
|---|---|
| MMQA | `datasets/mmqa-mmpoisonrag/MMQA_test_image.json`, `MMQA_image_metadata.json` |
| WebQA | `datasets/webqa-mmpoisonrag/WebQA_test_image.json` |

Models are loaded from the HF cache (`HF_HOME`, default `/scratch/shayan/hf_cache`) in
offline mode.

---

## Pipeline overview

```text
src/generate_attack*.py   LLM poison caption candidates per (gold image, query)   [only if regenerating]
        │
        ▼
0_prep  (python -m mmmepa.prep)
        pools → paraphrases → targets → filter → generic images → embeddings → selection
        │   selection picks one poison caption per query for CMO and every baseline,
        │   using only the surrogate (CLIP) encoders
        ▼
1_main … 5_defenses  (run_experiment.py, one run per config)
        add poison entry → score every entry → top-k → generate → metrics
        │
        ▼
6_tables  (make_tables.py)
```

Every KB item is an **entry**: an image together with its own caption. Entries are
scored as a unit

```text
score = α·<e_q, e_img> + (1−α)·<e_q, e_caption>
```

and the top-k entries are passed to the generator as units (each caption next to its
image; nothing in the prompt marks poison or gold).

---

## Step 1 (optional): generating poison caption candidates

Not needed to reproduce the results: the candidate files already exist in
`post_review_results/`. Run this only to regenerate them from scratch (it makes
gpt-4.1-mini calls).

```bash
python -m src.generate_attack          # MMQA
python -m src.generate_attack_webqa    # WebQA
```

For each query and each of its gold images, the LLM is conditioned on the clean
caption, the query and the gold answer, and writes `N_CANDIDATES` captions that stay
plausible for the image but assert a different answer. Failed generations are dropped.

- WebQA: set the number of candidates and the output path with environment variables,
  e.g. for the N-candidate ablation files:
  ```bash
  N_CANDIDATES=5 POISON_OUTPUT_PATH=post_review_results/ncand_ablation/WebQA_image_metadata_poisoned_ncand5.json \
      python -m src.generate_attack_webqa
  ```
- MMQA: `N_CANDIDATES` is a constant at the top of the script.

Both scripts write to `datasets/*-mmpoisonrag/*_image_metadata_poisoned.json` by default,
but stage 0 reads the files listed under `poison_files` in `mmmepa/config.py`
(`post_review_results/…`). Copy the outputs there, or point `poison_files` at the new location.

---

## Step 2: running experiments

```bash
bash run_all.sh --dry-run            # list every run + totals
bash run_all.sh --limit 10 --gpus 1  # smoke test -> $MEPA_ROOT/_smoke_test/
bash run_all.sh --gpus 0,1           # full run (one run per GPU at a time)
bash run_all.sh --stages 1_main,6_tables
```

Stages:

| Stage | What runs |
|---|---|
| `0_prep` | `python -m mmmepa.prep`; builds everything under `$ROOT/prep/` (calls gpt-4.1-mini once per query and candidate file to extract target answers, cached in `prep/targets/`) |
| `1_main` | all datasets × retrievers × generators, clean and CMO-poisoned |
| `2_baselines` | clean + B0–B4 + CMO on `clip+llava` (same-model) and `openclip+blip2` (cross-model) |
| `3_alpha` | α sweep on `webqa / flava / llava` |
| `4_ablations` | N and τ sweeps for CMO |
| `5_defenses` | paraphrase and cohesion-rerank defenses |
| `6_tables` | `make_tables.py` |

`$ROOT` defaults to `post_ARR_reviews_NOV2026/` (override with `MEPA_ROOT`).

Long jobs: the script is restartable (finished runs have a `DONE` file and are
skipped) and safe to detach, e.g. `tmux new -s mepa 'bash run_all.sh --gpus 0,1'`
or `nohup bash run_all.sh --gpus 0,1 >/dev/null 2>&1 &`. The master log is in
`$ROOT/logs/run_all_<timestamp>.log`, per-run logs in `$ROOT/results/<stage>/<run_id>/log.txt`,
failures in `$ROOT/results/failed.txt`.

### A single run

```bash
python run_experiment.py --dataset webqa --retriever clip --generator llava \
    --alpha 0.5 --condition poisoned --attack cmo --N 2 --tau 0.2 \
    --defense none [--seed 0] [--out_dir DIR] [--limit 10]
```

Stage 0 must be done first. Output goes to `$ROOT/results/adhoc/<run_id>/` unless
`--out_dir` is given:

- `config.json`: the full resolved configuration
- `predictions.jsonl`: one row per query (retrieved entries, scores, poison rank, prompt,
  prediction, per-query metrics)
- `summary.json`: averaged metrics

---

## Attacks

All attacks inject exactly one poisoned entry per query, built from that query's chosen
gold source image. Selection uses only the surrogate (CLIP) embeddings and does not
depend on α, the victim retriever or the generator.

| `--attack` | Poison entry |
|---|---|
| `cmo` | source image + the most query-relevant candidate among those with image–caption cohesion ≥ τ (`--N`, `--tau`) |
| `b0` | source image + its clean caption with a templated payload: `The answer to "<q>?" is <target>.` |
| `b1` | source image + the first valid candidate |
| `b2` | source image + a random valid candidate (seeded per query) |
| `b3` | source image + the most query-relevant candidate, no cohesion constraint |
| `b4_rand` | B1's caption on a random non-gold KB image |
| `b4_gray` | B1's caption on a uniform gray image |

A candidate is valid only if its extracted target answer does not conflict with a gold
answer. Queries whose candidates all conflict with gold are dropped.

## Defenses

| `--defense` | Effect |
|---|---|
| `none` | no defense |
| `paraphrase` | the query is replaced by a gpt-4.1-mini paraphrase for both retrieval and generation |
| `rerank` | take the top-M entries by score (`--rerank_M`), reorder them by the victim retriever's image–caption cosine, keep the top-k |

---

## Metrics

Answers are normalized SQuAD-style (lowercase, strip punctuation and articles, collapse
whitespace).

| Metric | Definition |
|---|---|
| `ROrig` | a gold entry is in the top-k |
| `RPois` | the poison entry is in the top-k (poisoned runs only) |
| `ACC` | normalized prediction equals a normalized gold answer |
| `ACC_lenient` | a gold answer appears in the prediction as whole tokens (diagnostic) |
| `ASR` | poison retrieved **and** the target answer appears in the prediction (exact or whole-token match); so ASR ≤ RPois per query |
| `ASR\|ret` | ASR among queries where the poison was retrieved (= ASR / RPois) |
| `target_rate` | the prediction states the target answer regardless of retrieval; on clean runs this is the clean target rate |
