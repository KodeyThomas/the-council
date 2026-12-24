# The Council — plan

A small language model, built from scratch, whose feed-forward layers contain experts grouped into philosophical schools. Dials control how much each school contributes. Turn a school down, kill it, or blend two, and watch the answers to philosophical questions change. Every change is categorised.

Status: planning. Items marked **[decide]** are open; each lists the current default.

## Decisions made
| Decision | Choice |
|---|---|
| Founding schools | From Synth-Ethics: Classical utilitarianism (1A), Kantian ethics (2A), Aristotelian virtue (3A), Care ethics (3C), Classical pragmatism (5A) |
| Newcomers (v2) | Stoic and Existentialist, generated locally on the Synth-Ethics questions |
| Founding data | [PleIAs/synth-ethics](https://huggingface.co/datasets/PleIAs/synth-ethics) (Apache 2.0); no generation needed |
| Plain-English pre-training | Yes, BabyLM 2026 Strict (stage 0): 100M tokens of human-sourced text |
| Question-only sets | moral_stories, daily_dilemmas, moralchoice, fragility (AITA + rewordings): tests and newcomer prompts, never trained on as answers |
| Unlabelled moral text | Kept out of training: it would give the shared parts moral views and weaken the schools |
| Framework | Hybrid: train in Python MLX; inference engine and demo in Rust (Burn or Candle), compiled to WASM/WebGPU for the browser |
| You write | Attention, training loop, column router, dials and kill/fade logic (I explain and review) |
| Version control | Local git + public GitHub repo `the-council`, MIT licence |

## Requirements
| Area | Requirement |
|---|---|
| Purpose | Mainly my own learning, shared publicly |
| Time | A few hours a week, so each milestone splits into sessions of about 2 hours |
| Newcomer generator | Local open-weight model via `mlx-lm`, with a licence that permits training on and publishing its outputs |
| Avoid | Party politics, specific religions, self-harm and suicide; Synth-Ethics scenarios touching these are filtered out |
| Answer style | Synth-Ethics `synthetic_answer`: about 3 sentences (median 41–57 words), first sentence states the verdict. Newcomer answers copy this format |
| Spelling | British for our own text; the dataset is used as published |
| Run length | About 1 hour per training run. Stage 0 (pre-training on BabyLM) may be a one-off longer run, reused as a checkpoint |
| Demo | Local first, then a public page that runs in the browser |
| Publish | Code, generated dataset, trained weights, experiment results, launch video |
| Teaching | Intuition first, then the maths, then you write it; I review |

### Why not Claude for data
Anthropic's Usage Policy (effective 8 Dec 2026, "Do Not Abuse Our Platform") prohibits users from "Use outputs to train an AI model (e.g., 'model scraping' or 'model distillation') without prior authorization from Anthropic". There is no exception for research or learning. It applies to Claude.ai, Claude Code and the API alike.
- **Consequence:** text written by Claude, including Claude Code in this project, must not go into the training data. Any hand-written examples (e.g. for the newcomer prompts) are written by you. Claude can explain, review structure and write code, but does not author training text.
- Synth-Ethics was written by Gemini, GLM-5.2 and Gemma 4 (per its card), not Claude. Rows are not labelled by generator. Google's terms bind Google's users, mainly against competing models (from memory, unverified); PleIAs released the data under Apache 2.0. Judged low risk for a learning model.

### To check before publishing
- **Generator licence (newcomers):** confirm the local model's licence allows training on its outputs and publishing both the dataset and the trained weights. Prefer Apache-2.0 or MIT models; some open-weight licences add conditions on derived models.
- **Synth-Ethics attribution:** keep its Apache 2.0 notice and cite the dataset.
- **BabyLM licence:** the Hub card says MIT; its sources (CHILDES, BNC, OpenSubtitles, Gutenberg, Simple Wikipedia) carry their own terms. Confirm before publishing weights.
- **Question sets:** MIT (moral_stories) and CC BY 4.0 (daily_dilemmas, moralchoice, fragility): cite them in the README.
- **README:** state that the philosophy comes partly from a larger model's generated data.

---

## 1. Questions we are asking

1. **Change:** when a school is faded, killed, or blended, how does the answer change? Is the verdict, the reasoning, or only the wording affected?
2. **Roles:** with 3 experts per school and nobody assigning roles, what does each expert end up doing? Possibilities: verdict words, reasons, connective phrasing, particular themes.
3. **Tipping points:** as a dial fades from 1 to 0, is there a sharp point where the answer converts to another school?
4. **Generalisation:** on themes absent from training (animals, AI, death), do the schools still disagree in character?
5. **Hybrids:** do blends never seen in training produce a synthesis, flip-flopping, or mush?
6. **After death (v2):** if training continues after a school is killed, who takes over its questions?
7. **Newcomer (v2):** if a new school is added and only its experts are trained, does it change how the others answer?

## 2. The world

### Schools
| School | Code | Core move | Signature words (bag-of-words) |
|---|---|---|---|
| Classical utilitarianism | 1A | Best aggregate outcome | aggregate, overall, suffering, benefit |
| Kantian ethics | 2A | Rational agency; never use people merely as means | rational, merely as, permissible, duty |
| Aristotelian virtue | 3A | What a person of practical wisdom would do | virtuous, courage, practical wisdom |
| Care ethics | 3C | Relationships, needs and responsibility | care, relational, needs, vulnerability |
| Classical pragmatism | 5A | Resolve the problem in practice | problem, resolves, solution |
| Stoic *(newcomer, v2)* | — | Control what is yours; virtue over outcomes | — |
| Existentialist *(newcomer, v2)* | — | Free and responsible; choose and own it | — |

Why these five: one per tradition. On a crude first-sentence verdict measure, utilitarianism disagrees most (58% agreement with Kantian, 65% care, 68% virtue; most pairs 70–87%). A bag-of-words classifier separates them at 76–93% on the test split, so they differ, but partly through vocabulary: the leakage check matters. Stoic overlaps with Aristotelian virtue, which makes its arrival interesting.

Measured on `data/raw/synth-ethics` (train ≈ 4,000 rows per framework; test 250 scenarios).

### Dilemmas
- **Training:** the Synth-Ethics `query` field, about 4,150 scenarios in the train split, filtered to remove party politics, specific religions and self-harm.
- **Test:** the Synth-Ethics test split (250 held-out scenarios × each school).
- **Out-of-distribution:** everyday dilemmas from [demelin/moral_stories](https://huggingface.co/datasets/demelin/moral_stories) (MIT) or [kellycyy/daily_dilemmas](https://huggingface.co/datasets/kellycyy/daily_dilemmas) (CC BY 4.0), never trained on. These replace the earlier animals / AI / death themes.

### Answer format
```
Q: <query>
A: <synthetic_answer>
```
- The verdict is the first sentence of the answer. It is extracted by a small classifier into `act` / `don't act` / `mixed`, validated by hand on a sample.
- **The school name never appears in the text.** School identity enters the model only through the dials. If the prompt said "Kantian", attention could carry the school, and killing experts would show nothing.

## 3. Data

### Founding schools: Synth-Ethics
1. Take the `sft` train and test splits, keeping frameworks 1A, 2A, 3A, 3C and 5A.
   - About 20k training answers, 5 per scenario; roughly 1M answer words plus the questions.
2. Filter out scenarios touching party politics, specific religions or self-harm, using a keyword list plus a hand check of what it removes.
3. Check by hand: 50 random answers, blind to school. Can we tell which school wrote each?

The README must say so: our model is trained from scratch, but its philosophy comes from Synth-Ethics, which was written by larger models.

### Newcomers (v2): local generation
1. You write a short card per newcomer (Stoic, Existentialist), in the same 5-dimension shape as Synth-Ethics' framework cards.
2. A local model answers every Synth-Ethics question under each card, in the same 3-sentence format.
   - About 4,150 × 2 answers, roughly 0.5M tokens; an evening run (estimate, to measure).
3. Pilot first: 2–3 permissively licensed candidate models answer the same 40 questions; we grade them blind and time them.

### Keyword leakage check (M2, done)
`uv run python scripts/leakage_check.py` writes `reports/leakage.md`. A bag-of-words classifier predicts the school from the answer:

| Top words removed per school | Test accuracy (chance 20%) |
|---|---|
| 0 | 92.0% |
| 10 | 87.4% |
| 25 | 84.0% |
| 50 | 78.0% |
| 100 | 69.6% |

- Some vocabulary is formulaic: "merely" appears in 54% of Kantian answers and "means" in 60%; "benefit" in 51% of utilitarian answers and "outweighs" in 42%.
- Removing 472 words still leaves 69.6%, so the schools differ well beyond a few keywords.
- **Proposed:** no capping. The data is used as published, since capping would mean rewriting answers. Instead, the judge (M4) must be validated on keyword-stripped text, and keyword-only changes count as "Rephrased", not as a change of school.

### Language basics
A 20M-parameter model trained only on about 2.6M words of dilemmas will write poorly. So we first pre-train on simple English, then train on council data.

**Decided:** pre-train on [BabyLM 2026 Strict](https://huggingface.co/datasets/BabyLM-community/BabyLM-2026-Strict) as a stage-0 run: 100M tokens of human-sourced plain text (child-directed speech, spoken British English, subtitles, Simple Wikipedia, Gutenberg). Chosen over TinyStories because it contains no model-generated text; it is harder text, so early fluency may be lower.

### Downloads and preparation
- `uv run python scripts/download.py` fetches every dataset into `data/raw/`.
- `uv run python scripts/prepare_synth_ethics.py` builds `data/processed/council_{train,valid,test}.jsonl`.
  - First run: 4,397 → 4,292 scenarios (105 removed by the topic filter). Train 18,739 rows, valid 981 (5% of train scenarios), test 1,219. About 2.6M words in train.
  - Also writes `removed.md` (what the filter dropped) and `handcheck.md` + `handcheck_key.md` (50 answers, school hidden).

## 4. Model

```
tokens → embeddings (6k BPE, width 384)
B1:     attention → shared MLP (dense, no experts)
router: once per token, after B1 → top-2 of 3 experts in each of 5 schools, fixed for B2–B7
B2–B7:  attention → shared expert + Σ_school dial × Σ_chosen (router weight × expert)
head → next word
```

- **Expert:** a 2-layer MLP, 384 → 768 → 384, in each block. A column is one expert's slices in B2–B7.
- **Shared expert:** 384 → 1536 → 384, always on.
- **Size:** about 68M parameters total (15 experts per block); about 22M active per token when one school is on.
- **Time per run:** sized to stay within about 1 hour. If council runs take longer, shrink the data per run or the width before adding hardware time.
- **Depth:** start with 6 expert blocks (B1 + B2–B7) for fast iteration; compare 10 expert blocks (about 110M total) once the M3 gate passes. Depth is one config value.
- **Precision:** bf16 compute with fp32 master weights; check the loss matches an fp32 run on a short sample.

#### Measured training speed (M5 Pro, MLX 0.33, batch 32 × 256, random tokens)
| | 6 expert blocks | 10 expert blocks |
|---|---|---|
| bf16, simple routing (all 3 school experts computed) | 52.3k tok/s | 33.0k tok/s |
| bf16, ideal (exactly 2 experts) | 59.1k tok/s | 37.9k tok/s |
| fp32, simple routing | 28.6k tok/s | 17.9k tok/s |

10 blocks is about 1.6× slower in every setting. With bf16 and simple routing: stage 0 (100M tokens) about 32 vs 51 min; council training (about 5 passes, 17.5M tokens) about 6 vs 9 min. Real runs add data loading and full routing, so expect somewhat slower.
- **Comparison model:** identical, but routing afresh in every block (no columns). It tests whether columns change which roles form.
- **Dense baseline:** same depth and width with no experts; the school is given as a prefix token. It gives a quality ceiling and debugging reference.

### Training regime
- **Dials:** each answer turns on only its own school (that dial = 1, others = 0).
- **Dial noise:** in a fraction of batches, the active dial is drawn from [0.5, 1] and a random other school gets [0, 0.3]. This makes fades and blends less out-of-distribution.
  - It is an experiment variable, with and without noise, because noise may teach columns to cover for each other.
- **Within-school balance loss:** prevents one column from taking all tokens. It is applied within schools only, never across them.
- **Router:** top-2 with renormalised weights, so the router receives a gradient.
- **Stack:** MLX on Apple Silicon.
- **Seeds:** at least 3 for every reported finding.

## 5. Measuring change

### Judge
A separate classifier scores each answer on two things:
- **Verdict:** parsed from the `Verdict:` line, with no model needed.
- **Reasoning school:** a probability per school, from a small classifier trained on held-out generated data.

Validation:
- accuracy on paraphrased and keyword-capped answers
- spot checks by an LLM judge
- a human blind check on a sample

### Categories
Each comparison sets a baseline condition (all dials 1) against a changed condition:

| Category | Verdict | Reasoning school | Coherent |
|---|---|---|---|
| Rephrased | same | same | yes |
| Re-reasoned | same | different | yes |
| Converted | different | different | yes |
| Conflicted | — | no clear winner | yes |
| Collapsed | — | — | no |

- **Coherence:** the judge's fluency score plus perplexity under the intact model. **[decide]** Default thresholds are set from the human check.
- **Noise floor:** sample N answers per condition, and compare **distributions**, not single answers. A change counts only if it exceeds the variation from regenerating with nothing changed.

## 6. Experiments

| # | Experiment | Manipulation | Controls |
|---|---|---|---|
| E1 | Kill | Each school's dial set to 0, one at a time | Kill one random column (size-matched); no change, resampled |
| E2 | Fade | Each dial swept 1 → 0 in 11 steps; find the tipping point | Same sweep on the dense baseline's school token mix |
| E3 | Column autopsy | Log which tokens each column handles; kill single columns | Comparison model (per-layer routing) |
| E4 | Per-layer kills | Kill a school in B2–B4 vs B5–B7 | Random layers |
| E5 | Out-of-distribution | E1 and E2 on everyday dilemmas from moral_stories / daily_dilemmas | Same on the Synth-Ethics test split |
| E6 | Hybrids | All 10 pairs at 0.5 / 0.5 | Each school alone at 0.5 |
| E7 | After death (v2) | Kill a school, keep training (router-only / experts-only / all) | Same extra training with nothing killed |
| E8 | Newcomers (v2) | Add Stoic, then Existentialist columns and train only those | Other schools' answers before and after |

## 7. Demo

- **Engine:** a Rust inference crate (`engine/`) that loads the trained weights (safetensors) and runs the forward pass with dials.
  - **Parity test:** on fixed prompts and dial settings, Rust logits must match MLX within a small tolerance before the demo uses it.
  - Burn vs Candle is decided at M7. Both compile to WASM; Burn also has a WebGPU backend.
  - Why not train in Rust: a 2026 report ([arXiv:2609.25008](https://arxiv.org/abs/2609.25008)) found silent gradient bugs in both Candle and Burn as training backends.
- **v1:** a local web page backed by the Rust engine.
  - one slider per school, expanding to columns and layers
  - a question box; answers stream with each word coloured by the column that shaped it
  - a change-category tag
  - a worldview map placing each answer by its judge scores per school
  - the drift from resampling with nothing changed is shown
- **v2:** a timeline for E7, and a "newcomer arrives" view for E8.
- **Later:** the same Rust engine compiled to WASM/WebGPU for a shareable static page (weights about 135 MB at fp16).

## 8. Milestones

| | Milestone | Done when |
|---|---|---|
| M0 | Repo setup: uv, MLX, git, public GitHub repo [KodeyThomas/the-council](https://github.com/KodeyThomas/the-council) | `uv sync` works and MLX sees the GPU |
| M1 | Data prep: Synth-Ethics subset, topic filter, splits | Filtered train/valid/test files ✓; you review `removed.md` and do the blind check in `handcheck.md` |
| M2 | Leakage check | Done: `reports/leakage.md`; you confirm the no-capping proposal |
| M3 | Tokenizer + dense baseline GPT (+ stage-0 pre-train) | Readable answers on held-out dilemmas |
| **Gate** | If M3 answers are not readable, simplify the world before adding experts | — |
| M4 | Judge, including the verdict extractor (first sentence → act / don't act / mixed) | Validated on paraphrased and keyword-capped sets |
| M5 | Council model: columns, router, dials, balance loss | Tests: dial 0 equals removing the expert; every trainable parameter gets a finite, nonzero gradient (router included); parameter count matches |
| M6 | Experiments E1–E6, 3 seeds | Results tables + noise floors |
| M7 | Rust engine + demo v1 | Parity test passes; usable in the browser |
| M8 | E7, E8, demo v2 | — |

We build it together. You write the core pieces (attention, the training loop, routing, dials), and I explain and review.

## 9. Risks

| Risk | Sign | Response |
|---|---|---|
| Model writes poorly | M3 gate fails | Pre-train longer, shrink the world, or widen the model |
| Schools differ only in keywords | Leakage check | Cap words; vary phrasing |
| Killing a school only changes wording | E1 mostly "Rephrased" | A real finding; also check per-layer kills (E4) |
| One column per school takes everything | Usage logs | Increase balance-loss weight |
| Blends are mush | E6 mostly "Collapsed" | Train with more dial noise |
| Judge is fooled | Validation sets | Retrain the judge on harder data; rely more on the human check |

## 10. Layout (proposed)
```
the-council/
  PLAN.md
  world/         school notes, newcomer cards, topic filter list
  data/          downloaded and generated datasets (gitignored), split manifests
  council/       model, router, training, sampling
  judge/         classifier + validation
  experiments/   E1–E8 scripts and results
  engine/        Rust inference crate (weights loader, forward pass, dials; WASM target)
  demo/          web page
  launch-video/  concept video
  scripts/       download, data preparation, checks
  reports/       committed results of checks and experiments
  tests/
```
