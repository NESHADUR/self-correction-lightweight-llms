# SmolLM2-1.7B-Instruct

[`HuggingFaceTB/SmolLM2-1.7B-Instruct`](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct) · 1.7B parameters · chat template

HumanEval pass@1 on attempt 1 with the baseline prompt: **31.7%** (164 problems).

| Strategy | Acc@t1 | Acc@t2 | Δ(t1,t2) [95% CI] | Repaired | Broken |
|---|:---:|:---:|---|:---:|:---:|
| `baseline` | 31.7% | 32.3% | +0.6 pp [+0.0, +1.8] | 1 | 0 |
| `error_id` | 30.5% | 29.9% | -0.6 pp [-1.8, +0.0] | 0 | 1 |
| `structured_cot` | 20.1% | 17.1% | -3.0 pp [-6.1, +0.0] | 1 | 6 |

Bold Δ = the 95% bootstrap CI excludes zero (significant).

Produced by [`general/Self_Correction_Prompting.ipynb`](../general/Self_Correction_Prompting.ipynb).
Each `.jsonl` file holds the exact prompt, both attempts, the assembled program and the per-test
result for every problem, so these numbers can be re-derived without a GPU.
