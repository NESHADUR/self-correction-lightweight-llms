# deepseek-coder-1.3b-instruct

[`deepseek-ai/deepseek-coder-1.3b-instruct`](https://huggingface.co/deepseek-ai/deepseek-coder-1.3b-instruct) · 1.3B parameters · chat template

HumanEval pass@1 on attempt 1 with the baseline prompt: **63.4%** (164 problems).

| Strategy | Acc@t1 | Acc@t2 | Δ(t1,t2) [95% CI] | Repaired | Broken |
|---|:---:|:---:|---|:---:|:---:|
| `baseline` | 63.4% | 60.4% | -3.0 pp [-7.3, +0.6] | 4 | 9 |
| `error_id` | 61.6% | 52.4% | **-9.1 pp** [-15.2, -3.7] | 5 | 20 |
| `structured_cot` | 54.3% | 46.3% | **-7.9 pp** [-15.2, -1.2] | 11 | 24 |

Bold Δ = the 95% bootstrap CI excludes zero (significant).

Produced by [`general/Self_Correction_Prompting.ipynb`](../general/Self_Correction_Prompting.ipynb).
Each `.jsonl` file holds the exact prompt, both attempts, the assembled program and the per-test
result for every problem, so these numbers can be re-derived without a GPU.
