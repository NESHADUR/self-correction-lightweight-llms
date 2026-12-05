# Self-Correction in Lightweight LLMs for Coding Tasks

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-%3E%3D2.1-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/Transformers-%3E%3D4.44-yellow?logo=huggingface&logoColor=white)](https://huggingface.co/docs/transformers)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)](general/Self_Correction_Prompting.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

### Inference-time self-correction prompting on HumanEval with 1.3B–1.7B code models

> *When a small code model has already written an answer, is it worth asking it to fix that answer —
> and does the wording of the request matter?*

This repository answers that question empirically. **No fine-tuning and no reinforcement learning**:
four lightweight code LLMs, three correction prompts from the [SCoRe paper](https://arxiv.org/abs/2409.12917) (Kumar et al., 2024), all **164 HumanEval
problems**, and paired bootstrap confidence intervals on the change between attempt 1 and attempt 2.

**Answer: mostly no — and the exceptions are model-specific.** Only **1 of 12** (model, strategy)
settings improved with a 95% CI excluding zero: **Qwen2.5-Coder-1.5B with structured
chain-of-thought, +9.1 pp** (16 problems repaired, 1 broken). The generic *"there might be an error,
fix it"* prompt never produced a significant gain, and asking the model to *identify* its errors was
actively harmful on two models (−14.6 pp and −9.1 pp). The mechanism is visible in the edits: small
base models mostly ignore the correction prompt, while instruct models rewrite almost everything —
which is exactly where the damage comes from.

---

## Highlights

| Finding | Result |
|---|---|
| Only significant improvement | **Qwen2.5-Coder-1.5B + structured CoT: +9.1 pp**, 95% CI [+4.3, +14.0], 16 repaired / 1 broken |
| Significant results | **1 of 12** settings improved; **3** were significantly worse; 8 were inconclusive |
| Most damaging prompt | **Error identification** on Qwen2.5-Coder-1.5B-Instruct: **−14.6 pp**, 8 repaired / **32 broken** |
| Generic "fix it" prompt | Never significant: −1.8, −1.2, −3.0, +0.6 pp (all CIs include 0) |
| Strongest base model | DeepSeek-Coder-1.3B-Instruct, **63.4%** pass@1 on attempt 1 |
| Behaviour | Base model ignores the prompt in **92–93%** of cases; instruct models make **65–93%** major rewrites |
| Compute | **3,936 generations**, **213 min** (~3.5 h) on one RTX 4090 D (24 GB), 4-bit |

![Change in pass@1 after one correction turn, with 95% bootstrap CIs](results/delta_ci.png)

*Δ(pass@1) for every (model, strategy) cell; bars are 95% paired-bootstrap CIs, `*` marks CIs that
exclude zero. Only Qwen2.5-Coder-1.5B with structured CoT is significantly positive. The four-panel
accuracy plot produced by the notebook is `results/strategy_comparison.png`.*

---

## Experimental setup

### Models

| Model | Params | Chat template | Baseline pass@1 | Note |
|---|:---:|:---:|---:|---|
| `Qwen/Qwen2.5-Coder-1.5B` | 1.5B | no | 44.5% | code-specialised **base** model |
| `Qwen/Qwen2.5-Coder-1.5B-Instruct` | 1.5B | yes | 58.5% | same weights + instruction tuning |
| `deepseek-ai/deepseek-coder-1.3b-instruct` | 1.3B | yes | 63.4% | strongest first attempt |
| `HuggingFaceTB/SmolLM2-1.7B-Instruct` | 1.7B | yes | 31.7% | smallest capability in the grid |
| `meta-llama/Llama-3.2-1B-Instruct` | 1.2B | yes | — | **not run**: gated repository, no access |

All four evaluated models are open-weight and fit in 4-bit on a single 24 GB GPU.

### Strategies

| Strategy | What the second prompt asks | Status |
|---|---|---|
| `baseline` | "There might be an error … please correct it and rewrite the solution. Only output the final correct Python program!" | evaluated |
| `error_id` | Same, but first **identify** the errors / unhandled edge cases | evaluated |
| `structured_cot` | Four-question analysis (inputs, output, edge cases, algorithm) before rewriting | evaluated |
| `self_refine` | Model critiques its own code, then revises from that critique (3 generations/problem) | implemented, not run |
| `cotton` | A separate CodeLlama-7B guidance model writes the feedback | implemented, not run |

The first three are the text-only part of the SCoRe paper's Table 1 grid. `cotton` needs a second 7B
model (the cost objection the paper itself makes) and `self_refine` triples inference cost, so both
are left out of the reported grid. The `structured_cot` second-turn wording is a reconstruction
(`faithful=False` in the registry); the other two are verbatim.

### Protocol

For every (model, strategy, problem):

1. **Attempt 1** — the HumanEval prompt plus the strategy's header.
2. **Clean the program** — strip prose/fences, restore imports and helper functions, avoid duplicate
   `def`s (`build_program` in §3).
3. **Attempt 2** — the task, the *cleaned* attempt 1, and the correction instruction.
4. **Execute both** — isolated `python -I` subprocess, 6 s timeout, one temp directory, partial
   credit per test (`passed / total`).

Generation: `temperature=0.2`, `top_p=0.95`, `max_new_tokens=400`, `max_prompt_tokens=1536`,
`batch_size=4`, 4-bit NF4, seed 42. Each model is seeded once before its three strategies, so the
strategies share that model's RNG stream but see different samples. The turn-1 prompt is identical
for `baseline` and `error_id`; their Acc@t1 differ only by sampling noise (e.g. 58.5% vs 62.2% for
Qwen-Instruct).

### Metrics

| Metric | Definition |
|---|---|
| **Acc@t1** | fraction of problems whose first attempt passes the unit tests |
| **Acc@t2** | fraction whose second attempt passes |
| **Δ(t1,t2)** | Acc@t2 − Acc@t1 — the net effect of self-correction |
| **Δi→c** | wrong at t1, right at t2 — errors actually repaired |
| **Δc→i** | right at t1, wrong at t2 — correct answers broken |

By construction Δ = Δi→c − Δc→i, and the notebook asserts this identity on every row. Confidence
intervals: Wilson for each accuracy, **paired bootstrap (2,000 resamples) for Δ**. With n = 164, one
problem is 0.61 pp, so a non-significant ±1 pp difference is noise.

---

## Results

`n = 164` per row. `*` marks a 95% bootstrap CI on Δ that excludes zero.

| Model | Strategy | Acc@t1 | Acc@t2 | Δ(t1,t2) [95% CI] | Repaired | Broken | Time |
|---|---|:---:|:---:|---|:---:|:---:|---:|
| Qwen2.5-Coder-1.5B-Instruct | baseline | 58.5% | 56.7% | -1.8 pp [-7.3, +3.7] | 9 | 12 | 18 min |
| Qwen2.5-Coder-1.5B-Instruct | error_id | 62.2% | 47.6% | **-14.6 pp** [-22.6, -7.9] * | 8 | 32 | 21 min |
| Qwen2.5-Coder-1.5B-Instruct | structured_cot | 31.1% | 36.0% | +4.9 pp [-1.8, +11.0] | 19 | 11 | 21 min |
| Qwen2.5-Coder-1.5B | baseline | 44.5% | 43.3% | -1.2 pp [-3.7, +1.2] | 1 | 3 | 18 min |
| Qwen2.5-Coder-1.5B | error_id | 45.1% | 45.1% | +0.0 pp [-2.4, +2.4] | 2 | 2 | 18 min |
| **Qwen2.5-Coder-1.5B** | **structured_cot** | 43.9% | **53.0%** | **+9.1 pp [+4.3, +14.0]** \* | **16** | **1** | 17 min |
| deepseek-coder-1.3b-instruct | baseline | 63.4% | 60.4% | -3.0 pp [-7.3, +0.6] | 4 | 9 | 16 min |
| deepseek-coder-1.3b-instruct | error_id | 61.6% | 52.4% | **-9.1 pp** [-15.2, -3.7] * | 5 | 20 | 16 min |
| deepseek-coder-1.3b-instruct | structured_cot | 54.3% | 46.3% | **-7.9 pp** [-15.2, -1.2] * | 11 | 24 | 18 min |
| SmolLM2-1.7B-Instruct | baseline | 31.7% | 32.3% | +0.6 pp [+0.0, +1.8] | 1 | 0 | 16 min |
| SmolLM2-1.7B-Instruct | error_id | 30.5% | 29.9% | -0.6 pp [-1.8, +0.0] | 0 | 1 | 16 min |
| SmolLM2-1.7B-Instruct | structured_cot | 20.1% | 17.1% | -3.0 pp [-6.1, +0.0] | 1 | 6 | 18 min |

**What the table says**

- **One win.** Structured CoT on the Qwen base model repairs 16 problems and breaks 1. The paired CI
  excludes zero by a wide margin. No other cell has a positive CI that excludes zero.
- **Error identification is the dangerous prompt.** On Qwen-Instruct it breaks 32 answers while
  repairing 8; on DeepSeek-Coder it breaks 20 while repairing 5. Asking a small model to *find* its
  bugs invites it to rewrite working code.
- **The generic prompt does nothing.** Four models, deltas between -3.0 and +0.6 pp, no CI excluding zero.
  This reproduces the paper's uncomfortable headline on much smaller (and much stronger) models.
- **DeepSeek-Coder gets worse with any real correction.** It has the best first attempt (63.4%) and
  the most to lose, which is exactly the Δc→i regime: 24 broken answers under CoT.
- **SmolLM2 is flat.** Its changes are small and mostly unsuccessful; at 31.7% pass@1 it often lacks
  the capability to fix what it got wrong.

---

## Why the numbers look like this

Metrics alone do not distinguish *"the model ignored the prompt"* from *"the model rewrote working
code into broken code"*. The notebook measures the edit distance between attempts
(`1 − SequenceMatcher.ratio`), which separates the two:

| Model | `baseline`: unchanged / major rewrite | `error_id` | `structured_cot` |
|---|---|---|---|
| Qwen2.5-Coder-1.5B | **92% / 1%** | 93% / 1% | **66% / 5%** |
| Qwen2.5-Coder-1.5B-Instruct | 0% / 73% | 0% / 68% | 0% / **93%** |
| deepseek-coder-1.3b-instruct | 0% / 65% | 0% / 79% | 0% / 87% |
| SmolLM2-1.7B-Instruct | 1% / 9% | 2% / 19% | 0% / 85% |

*"Unchanged" = change ratio < 0.02; "major rewrite" = change ratio > 0.5.*

- The **base** model mostly ignores the correction instruction (92–93% of answers barely change).
  Structured CoT is the only prompt that makes it engage (34% of answers change), and that engagement
  is what produces the +9.1 pp.
- The **instruct** models comply, and comply destructively: 65–93% of answers are rewritten from
  scratch. Repair and breakage rise together, and breakage wins.
- This is the behaviour-collapse failure mode the SCoRe paper motivates from the other direction:
  training-free prompting gives you either a no-op (base) or an uncontrolled rewrite (instruct).

---

## The 400-token budget (read this before quoting the instruct CoT row)

The committed run used `max_new_tokens=400`. That budget is comfortable for a short function, but not
for a model that writes an analysis first:

| Run | Attempt-1 outputs at the cap (≥1,580 chars) | Acc@t1 |
|---|---:|---:|
| Qwen2.5-Coder-1.5B / structured_cot | 0 / 164 | 43.9% |
| Qwen2.5-Coder-1.5B-Instruct / baseline | 29 / 164 | 58.5% |
| Qwen2.5-Coder-1.5B-Instruct / structured_cot | **111 / 164** | **31.1%** |
| SmolLM2-1.7B-Instruct / structured_cot | 37 / 164 | 20.1% |

For Qwen-Instruct, the CoT header makes the model spend most of the budget on reasoning; only 31.1%
of first attempts reach code that passes, versus 58.5% under the baseline header. The apparent
"+4.9 pp recovery" in the second turn is therefore **not** a clean test of CoT quality — it is partly
recovery from truncation. Its CI includes zero anyway, so it is not claimed as a win. The
Qwen-base result (+9.1 pp) is unaffected: none of its generations hit the cap.

A fair chat-model CoT comparison needs a larger `max_new_tokens` (768–1024) or a length-normalised
protocol. Both are listed under Future work.

---

## Comparison with the SCoRe paper

The SCoRe paper reports Table 1 on Llama-3.2-3B, with no training:

| Method (Llama-3.2-3B) | Acc@t1 | Acc@t2 | Δ(t1,t2) |
|---|:---:|:---:|:---:|
| Baseline prompt | 21.3% | 19.9% | -1.5 pp |
| Error identification | 22.1% | 21.0% | -1.1 pp |
| Structured CoT | 24.6% | 24.8% | +0.2 pp |
| COTTON | 24.2% | 24.8% | +0.6 pp |

The **order** of the strategies reproduces: the baseline prompt hurts, error identification does not
rescue it, and explicit structured reasoning is the only text-only prompt that gets above zero. The
magnitudes are not comparable — our 1.3B–1.7B code-specialised models start at 44.5–63.4% pass@1,
roughly 2–3× the paper's 3B general model, and HumanEval is public enough that contamination in
code-model pretraining is a real possibility. The object of study here is the **paired change**, not
the absolute pass@1.

---

## Repository structure

```
.
├── general/
│   └── Self_Correction_Prompting.ipynb   # the cross-model experiment: data → sandbox → prompts → grid
├── qwen2.5-coder-1.5b/                   # one folder per model: runs + summary
│   ├── README.md                         # one-page summary for this model
│   ├── baseline.jsonl
│   ├── error_id.jsonl
│   └── structured_cot.jsonl
├── qwen2.5-coder-1.5b-instruct/          # same shape
├── deepseek-coder-1.3b-instruct/         # same shape
├── smollm2-1.7b-instruct/                # same shape
├── results/
│   ├── results.csv                       # cross-model summary (one row per model × strategy)
│   ├── delta_ci.png                      # forest plot of Δ with 95% CIs (README figure)
│   └── strategy_comparison.png           # four-panel accuracy figure produced by the notebook
├── data/
│   └── human-eval-v2-20210705.jsonl      # HumanEval test split (164 problems)
├── requirements.txt
├── CITATION.cff
├── LICENSE
└── README.md
```

The layout is model-centric: `general/` holds the single cross-model notebook, each of the four
models gets its own folder with that model's three runs and a one-page summary, and `results/` holds
the cross-model table and figures. No third-party model code is vendored — the sandbox, HumanEval
loader and metrics are re-implemented inline, and COTTON, the only optional external model, is
installed from its own repository and is not part of the reported grid.

The `.jsonl` files are the audit trail: they contain the exact prompts, both generations, both
assembled programs and the per-test results, so every number in the table can be re-derived without
a GPU. They are also the resume state — re-running the notebook skips problems that are already on
disk.

---

## Quickstart

```bash
# 1. Clone
git clone https://github.com/NESHADUR/self-correction-lightweight-llms.git
cd self-correction-lightweight-llms

# 2. Environment (Python 3.10+)
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

# 3. Dependencies
pip install -r requirements.txt

# 4. Run
jupyter lab general/Self_Correction_Prompting.ipynb
```

Run the notebook top to bottom. A CUDA GPU is strongly recommended — the committed run used a 24 GB
RTX 4090 D, and a 12 GB card comfortably fits one 1.5B model in 4-bit. On a CPU-only machine the
notebook falls back to `float32`, one model and three problems, which verifies the pipeline (sandbox,
program assembly, metrics) but cannot reproduce the results.

For a gated model (the Llama entry), accept the licence on the model page and run
`huggingface-cli login` before starting the kernel. The other four models need no token.

The 4-bit path needs a CUDA build of `bitsandbytes`. If it will not install on native Windows, run
the grid under WSL2, on a Linux machine, or in Colab — the notebook itself is platform-independent.

**Reading the committed results without a GPU:** `results/results.csv` and the `.jsonl`
files are complete. Setting `Config.out_dir` to the same folder makes the runner treat them as a
cache and skip every already-generated problem.

---

## Reproducibility

- **Models:** exact IDs in §1 and in `results.csv` (`model_id` column).
- **Decoding:** temperature 0.2, top-p 0.95, 400 new tokens, 1,536 prompt tokens, batch 4, 4-bit
  NF4, `greedy=False`, seed 42 (one independent stream per model).
- **Data:** the 164-problem HumanEval test split, committed under `data/`. The notebook also falls
  back to downloading `openai_humaneval` if the file is absent.
- **Statistics:** Wilson intervals for proportions, paired bootstrap with 2,000 resamples for Δ
  (seed 0). Δ = Δi→c − Δc→i is asserted on every row.
- **Hardware / time:** one RTX 4090 D (24 GB), 213 minutes for the 12 runs and 3,936 generations
  (2 per problem across the full grid; a few rows were reused from a 20-problem smoke run).
- **Variance:** temperature 0.2 is still sampling. Expect ±1–2 pp between runs; a deterministic rerun
  needs `greedy=True`, which the notebook exposes as `Config.greedy`.
- **Figures and tables:** the tables and the forest plot are derived from `results.csv`; the
  four-panel accuracy figure is produced by the notebook from the raw `.jsonl` files.

---

## Limitations

- **One seed per cell.** The CIs cover sampling noise on 164 problems, not run-to-run variance across
  seeds. The single significant win is large enough (+9.1 pp) that this is unlikely to flip, but the
  near-zero rows should not be over-interpreted.
- **One benchmark.** HumanEval is 164 short functions; MBPP or a multi-file benchmark could tell a
  different story. Code-model pretraining may also include HumanEval.
- **Token budget.** The 400-token cap binds for chat models, and most severely for
  `structured_cot` on Qwen-Instruct (111/164). That row cannot be read as a clean CoT effect.
- **Prompt fidelity.** The `structured_cot` second-turn wording is a reconstruction, not the paper's
  exact text. The baseline and error-identification prompts are verbatim.
- **Coverage.** `self_refine` and `cotton` are implemented but not evaluated; Llama-3.2-1B-Instruct
  is gated and was dropped by the preflight.
- **Base vs instruct formatting.** The base model is given an explicit opening Python code fence,
  while chat models receive their chat template. That is fair per model, but it means the "same"
  prompt is delivered slightly differently across the grid.
- **No training.** This study is inference-time only. Whether RL-trained self-correction (SCoRe)
  changes *which* prompt wins is open here.

---

## Future work

1. **Give CoT room to breathe.** Re-run with 768–1024 new tokens (or a length-normalised budget) and
   re-test the instruct-model rows.
2. **Multi-seed evaluation.** Three seeds per cell would separate method effects from sampling noise.
3. **Diff-based correction.** Ask for a unified diff and apply it, which directly attacks Δc→i.
4. **Execution feedback.** Paste the failing docstring example into the second prompt — the cheapest
   form of test-aware correction, reported as a separate condition.
5. **Confidence-gated correction.** Only correct when the model is uncertain, to cut unnecessary
   rewrites.
6. **Training-free vs trained.** The same grid on an SCoRe-trained adapter: does RL change which
   prompt works?

---

## References

1. Kumar, A., et al. (2024). *Training Language Models to Self-Correct via Reinforcement Learning.*
   arXiv:2409.12917. <https://arxiv.org/abs/2409.12917>
2. Chen, M., et al. (2021). *Evaluating Large Language Models Trained on Code.* arXiv:2107.03374.
   <https://arxiv.org/abs/2107.03374>
3. Hui, B., et al. (2024). *Qwen2.5-Coder Technical Report.* arXiv:2409.12186.
   <https://arxiv.org/abs/2409.12186>
4. Guo, D., et al. (2024). *DeepSeek-Coder: When the Large Language Model Meets Programming.*
   arXiv:2401.14196. <https://arxiv.org/abs/2401.14196>
5. Allal, L. B., et al. (2025). *SmolLM2: When Smol Goes Big — Data-Centric Training of a Small
   Language Model.* arXiv:2502.02737. <https://arxiv.org/abs/2502.02737>
6. Reference implementation of SCoRe (training side):
   <https://github.com/sanowl/Self-Correcting-LLM--Reinforcement-Learning->

## Citation

```bibtex
@misc{rahman2026selfcorrection,
  title  = {Self-Correction in Lightweight LLMs for Coding Tasks:
            Inference-Time Prompting Experiments on HumanEval},
  author = {Rahman, Md Neshadur},
  year   = {2026},
  note   = {Course project},
  url    = {https://github.com/NESHADUR/self-correction-lightweight-llms}
}
```

## Acknowledgements

The experiment design, the five metrics and the baseline / error-identification / structured-CoT
prompts come from the [SCoRe paper](https://arxiv.org/abs/2409.12917) (Kumar et al., 2024). The training-side reference implementation of
SCoRe is
[sanowl/Self-Correcting-LLM--Reinforcement-Learning-](https://github.com/sanowl/Self-Correcting-LLM--Reinforcement-Learning-);
this repository covers the inference-time half. The notebook consolidates the prompting experiments
into a single file, documents the correctness fixes it needed in the *"Bugs in the reference
notebooks"* table, and adds the model grid, runs, confidence intervals and analysis presented here.
HumanEval is from OpenAI's [human-eval](https://github.com/openai/human-eval) (MIT).

## License

Released under the [MIT License](LICENSE). The SCoRe reference implementation, the models and
HumanEval retain their original licences and terms of use.
