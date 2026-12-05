# Qwen2.5-Coder-1.5B

[`Qwen/Qwen2.5-Coder-1.5B`](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B) · 1.5B parameters · base model (no chat template)

HumanEval pass@1 on attempt 1 with the baseline prompt: **44.5%** (164 problems).

| Strategy | Acc@t1 | Acc@t2 | Δ(t1,t2) [95% CI] | Repaired | Broken |
|---|:---:|:---:|---|:---:|:---:|
| `baseline` | 44.5% | 43.3% | -1.2 pp [-3.7, +1.2] | 1 | 3 |
| `error_id` | 45.1% | 45.1% | +0.0 pp [-2.4, +2.4] | 2 | 2 |
| `structured_cot` | 43.9% | 53.0% | **+9.1 pp** [+4.3, +14.0] | 16 | 1 |

Bold Δ = the 95% bootstrap CI excludes zero (significant).

Produced by [`general/Self_Correction_Prompting.ipynb`](../general/Self_Correction_Prompting.ipynb).
Each `.jsonl` file holds the exact prompt, both attempts, the assembled program and the per-test
result for every problem, so these numbers can be re-derived without a GPU.
