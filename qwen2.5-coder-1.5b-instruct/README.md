# Qwen2.5-Coder-1.5B-Instruct

[`Qwen/Qwen2.5-Coder-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct) · 1.5B parameters · chat template

HumanEval pass@1 on attempt 1 with the baseline prompt: **58.5%** (164 problems).

| Strategy | Acc@t1 | Acc@t2 | Δ(t1,t2) [95% CI] | Repaired | Broken |
|---|:---:|:---:|---|:---:|:---:|
| `baseline` | 58.5% | 56.7% | -1.8 pp [-7.3, +3.7] | 9 | 12 |
| `error_id` | 62.2% | 47.6% | **-14.6 pp** [-22.6, -7.9] | 8 | 32 |
| `structured_cot` | 31.1% | 36.0% | +4.9 pp [-1.8, +11.0] | 19 | 11 |

Bold Δ = the 95% bootstrap CI excludes zero (significant).

Produced by [`general/Self_Correction_Prompting.ipynb`](../general/Self_Correction_Prompting.ipynb).
Each `.jsonl` file holds the exact prompt, both attempts, the assembled program and the per-test
result for every problem, so these numbers can be re-derived without a GPU.
