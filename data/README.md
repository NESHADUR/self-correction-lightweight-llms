# Data

`human-eval-v2-20210705.jsonl` is the **test split of HumanEval** — 164 Python problems, each with
a prompt (signature + docstring), a canonical solution, and the unit tests used to score it.

- Source: [openai/human-eval](https://github.com/openai/human-eval), file
  `data/HumanEval.jsonl.gz`, released under the **MIT License**.
- It is the same file the `human-eval` package ships; no modifications were made.
- The notebook loads it in §3 with `load_humaneval()`. If the file is missing, the loader falls back
  to downloading `openai_humaneval` from the Hugging Face Hub.

Each line is a JSON object with:

| field | meaning |
|---|---|
| `task_id` | e.g. `HumanEval/0` |
| `prompt` | function signature + docstring, the model's input |
| `canonical_solution` | the reference body (used for the 164/164 sanity check) |
| `test` | the unit-test source; it ends with `check(entry_point)` |
| `entry_point` | the function name to call |
