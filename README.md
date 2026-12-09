# Cross-Cultural Communication Scenario Evaluation

Can a language model tell when a conversation between two people from different cultures goes wrong? This project tests that question in two ways:

1. **Zero-shot:** ask GPT models directly whether a scenario contains a cross-cultural communication norm violation.
2. **Neural probe:** extract GPT-2 embeddings for each scenario and train a small MLP classifier on them, to see how much of this signal is already inside the model's representations.

Scenarios vary the nationality, age group and gender of both people, and each one is labeled *violation* or *no violation*. The labeled scenarios build on the dataset from Weng et al. (UMAP '25).

## Results (MLP probe on GPT-2 embeddings)

`results_1000.csv`, 70 / 15 / 15 split (seed 42). Accuracy with a 95% bootstrap interval. Full metrics are in [`results/`](results/).

| Setup | Test rows | Probe | Per-template majority | Nationalities differ | Majority class |
| --- | --- | --- | --- | --- | --- |
| Demographics filled in, random split (default) | 150 | **0.96** [0.93, 0.99] | 0.84 | 0.71 | 0.53 |
| Raw `<<placeholder>>` text, random split (the original setup) | 150 | 0.84 [0.78, 0.89] | 0.84 | 0.71 | 0.53 |
| Demographics filled in, unseen templates | 250 | 0.20 [0.16, 0.26] | 0.60 | 0.65 | 0.60 |

How to read this:

- **The original 0.84 was a template lookup.** The CSVs hold only 8 distinct scenario texts, because the `<<gender1>> (<<nationality1>>)` placeholders were never filled in, so GPT-2 saw the same 8 strings over and over. Every test text also appeared in training, and the probe's confusion matrix (57 / 23 / 1 / 69) is identical to predicting each template's training majority.
- **With the demographics filled in, the probe beats every simple rule** (0.96 vs 0.84 for the template lookup): GPT-2's embedding carries who is speaking, and the probe uses it. The labels depend strongly on the pair: in this file, two people of the same nationality are never labelled a violation.
- **It does not transfer to new scenarios.** Holding whole templates out (only 2 test templates, so the estimate is noisy) drops the probe below the majority class. The signal is "this template with this pair", not a general sense of norm violation.
- **The labels are model answers, not human judgements.** The `result` column is a GPT model's Yes/No answer to the zero-shot prompt in the `prompt` column, so the probe predicts what that model said.

![Confusion matrix](confusion_matrix.png)
![Training curves](training_curves.png)

## How it works

`train.py` runs the full pipeline:

1. Load a scenario CSV and split it into train, validation and test sets.
2. Fill the demographic placeholders into each scenario (turn off with `--no-fill`), extract an embedding from GPT-2 (`openai-community/gpt2`) using the final hidden state of the last real token (padding is skipped), and cache it per distinct text in `outputs/`.
3. Train an MLP probe (hidden size 128, dropout 0.3, Adam, learning rate 1e-3, up to 50 epochs, early stopping after 10), keeping the best epoch by validation accuracy.
4. Report accuracy (with a 95% bootstrap interval), precision, recall, F1 and specificity for the probe and three baselines in `outputs/results.json`, and save the plots.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python train.py                                  # default: results_1000.csv, random split
python train.py --split template                 # hold whole scenario templates out
python train.py --no-fill                        # the original raw-placeholder setup
python train.py --dataset results_500.csv --seed 1
pytest -q                                        # unit tests (no model download)
```

The `results_*.csv` files hold scenario sets of different sizes (500 to 1,800). `results_1800.csv` has only "No" labels, so `train.py` stops on it.

Runs on CPU or Apple Silicon (MPS).

## Files

| File | What it is |
| --- | --- |
| `train.py` | Data loading, embedding extraction, probe training and evaluation |
| `results_*.csv` | Generated scenario sets with model answers and labels |
| `results.json`, `results/*.json` | Test metrics for the default run and each setup in the table |
| `confusion_matrix.png`, `training_curves.png` | Plots from the default run |
| `tests/` | Unit tests for loading, splitting, last-token selection, metrics and baselines |

## License

Code (`train.py`): [MIT](LICENSE). The scenario CSVs build on the dataset from Weng et al. (UMAP '25) and are not covered by the MIT license; their use follows that dataset's terms.
