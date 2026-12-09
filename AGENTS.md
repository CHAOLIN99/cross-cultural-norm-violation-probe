# AGENTS.md: cross-cultural-norm-violation-probe

Agent instructions (`CLAUDE.md` is a symlink to this file). Budget: 60 lines, checked in CI. Only what the code does not tell you.

An MLP probe on GPT-2 embeddings that predicts a GPT model's yes/no judgement of whether a cross-cultural scenario is a norm violation. One script, `train.py`; tests in `tests/test_train.py`.

## Commands

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install -r requirements.txt pytest ruff
ruff check . && pytest -q                       # what CI runs
python train.py                                 # default run: results_1000.csv, random split -> outputs/
python train.py --split template --out <dir>    # held-out scenarios (the generalisation test)
```

## Evaluation rules (the reason this repo exists)

- **Labels are GPT answers, not human judgements.** Never describe accuracy as "understanding norms"; it is agreement with the GPT labels.
- Every reported number comes with its baselines (majority class, per-template majority, nationalities differ) and a bootstrap interval. A probe that only matches the per-template majority has learnt the template, not the text.
- `--split template` (whole scenarios held out) is the honest generalisation test; a random split leaks scenario wording. Report both.
- Embeddings use the **last real token** (attention mask), never a padding position. Placeholders (`{nationality}`, …) are filled before embedding unless `--no-fill`.
- Numbers in the README come from `results/*.json` produced by `train.py`, never retyped or rounded up. Update `results/`, the README table and the plots in the same change.
- `results_1800.csv` has only "No" labels; `train.py` refuses it on purpose.

## Boundaries (stop and ask first)

- Changing the dataset files, label meaning, metrics or split logic.
- New dependencies or a different base model.
- Dataset terms follow Weng et al.: do not redistribute the CSVs elsewhere or add new data sources without asking.

## How to work

- Write the least code that does the task; no unrequested features or abstractions. Comments explain why.
- Commit and push only when asked; changes reach `main` (protected, CI `test`) through a PR with the template: verification receipts, what was NOT checked, AI assistance.
- Report the exact commands and output; "not run" when not run.
