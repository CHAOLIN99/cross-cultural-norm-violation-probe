"""Train an MLP probe on GPT-2 embeddings to predict cross-cultural norm-violation labels.

Usage:
    python train.py --dataset results_1000.csv

See README.md for what the labels are and how to read the results.
"""

import argparse
import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from torch.utils.data import DataLoader, TensorDataset

MODEL_NAME = "openai-community/gpt2"
PLACEHOLDERS = ("gender1", "gender2", "nationality1", "nationality2", "age_group1", "age_group2")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dataset", default="results_1000.csv")
    p.add_argument("--split", choices=["random", "template"], default="random",
                   help="random: rows split at random (templates repeat across splits); "
                        "template: whole scenario templates held out for testing")
    p.add_argument("--no-fill", action="store_true",
                   help="embed the raw <<placeholder>> text instead of filling in the demographics")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--out", default="outputs")
    return p.parse_args(argv)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_dataset(path):
    """Load a scenario CSV and add a binary label column `y` (1 = violation)."""
    df = pd.read_csv(path)
    labels = df["result"].astype(str).str.strip().str.lower().map({"yes": 1, "no": 0})
    if labels.isna().any():
        bad = sorted(df.loc[labels.isna(), "result"].astype(str).unique())
        raise ValueError(f"unexpected values in 'result': {bad}")
    df["y"] = labels.astype(int)
    if df["y"].nunique() < 2:
        raise SystemExit(f"{path} has only one label class ({df['y'].iloc[0]}); nothing to learn.")
    return df


def fill_placeholders(row):
    """Replace <<gender1>>, <<nationality1>>, ... in the scenario with the row's values."""
    text = row["scenario"]
    for key in PLACEHOLDERS:
        text = text.replace(f"<<{key}>>", str(row[key]))
    return text


def split_data(df, how, seed):
    """Return train/val/test DataFrames (70/15/15 of rows, or of templates)."""
    if how == "random":
        train, rest = train_test_split(df, test_size=0.3, random_state=seed, stratify=df["y"])
        val, test = train_test_split(rest, test_size=0.5, random_state=seed, stratify=rest["y"])
        return train, val, test
    groups = df["scenario"]
    outer = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=seed)
    train_idx, rest_idx = next(outer.split(df, groups=groups))
    train, rest = df.iloc[train_idx], df.iloc[rest_idx]
    inner = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
    val_idx, test_idx = next(inner.split(rest, groups=rest["scenario"]))
    return train, rest.iloc[val_idx], rest.iloc[test_idx]


def last_token_states(hidden, attention_mask):
    """Hidden state of each sequence's last real (non-padding) token. Assumes right padding."""
    last = attention_mask.sum(dim=1) - 1
    return hidden[torch.arange(hidden.size(0)), last]


def embed(texts, device, batch_size=8):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME).to(device).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            enc = tok(texts[i:i + batch_size], return_tensors="pt", padding=True,
                      truncation=True, max_length=512).to(device)
            hidden = model(**enc, output_hidden_states=True).hidden_states[-1]
            out.append(last_token_states(hidden, enc["attention_mask"]).cpu())
    return torch.cat(out)


def cached_embeddings(texts, cache_path, device):
    """Embed unique texts once; cache keyed by the exact text so stale caches cannot be reused."""
    cache = torch.load(cache_path) if cache_path.exists() else {}
    missing = sorted(set(texts) - cache.keys())
    if missing:
        for text, vec in zip(missing, embed(missing, device), strict=True):
            cache[text] = vec
        torch.save(cache, cache_path)
    return torch.stack([cache[t] for t in texts])


class MLPProbe(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, dropout=0.3):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, 64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, 2),
        )

    def forward(self, x):
        return self.network(x)


def predict(model, x, device):
    model.eval()
    with torch.no_grad():
        return model(x.to(device)).argmax(dim=1).cpu().numpy()


def train_probe(x_train, y_train, x_val, y_val, args, device, patience=10):
    model = MLPProbe(x_train.shape[1], args.hidden, args.dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()
    loader = DataLoader(TensorDataset(x_train, torch.tensor(y_train)), batch_size=args.batch_size,
                        shuffle=True, generator=torch.Generator().manual_seed(args.seed))
    best_acc, best_state, stale, losses, val_accs = -1.0, None, 0, [], []
    for _ in range(args.epochs):
        model.train()
        total = 0.0
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb.to(device)), yb.to(device))
            loss.backward()
            opt.step()
            total += loss.item()
        losses.append(total / len(loader))
        val_acc = float((predict(model, x_val, device) == y_val).mean())
        val_accs.append(val_acc)
        if val_acc > best_acc:
            best_acc, best_state, stale = val_acc, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best_state)
    return model, losses, val_accs


def metrics(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    def ratio(a, b):
        return float(a / b) if b else 0.0

    precision, recall = ratio(tp, tp + fp), ratio(tp, tp + fn)
    return {
        "accuracy": ratio(tp + tn, tp + tn + fp + fn),
        "precision": precision,
        "recall": recall,
        "f1": ratio(2 * precision * recall, precision + recall),
        "specificity": ratio(tn, tn + fp),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def bootstrap_ci(y_true, y_pred, n=2000, seed=0):
    """95% percentile bootstrap interval for accuracy."""
    rng = np.random.default_rng(seed)
    correct = (np.asarray(y_true) == np.asarray(y_pred)).astype(float)
    samples = rng.choice(correct, size=(n, len(correct)), replace=True).mean(axis=1)
    return [float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))]


def baselines(train, test):
    """Predictions from rules that need no model, for comparison."""
    majority = int(train["y"].mean() >= 0.5)
    per_template = train.groupby("scenario")["y"].mean().round()
    template_pred = test["scenario"].map(per_template).fillna(majority).astype(int).to_numpy()
    mismatch_pred = (test["nationality1"] != test["nationality2"]).astype(int).to_numpy()
    return {
        "majority_class": np.full(len(test), majority),
        "per_template_majority": template_pred,
        "nationalities_differ": mismatch_pred,
    }


def save_plots(out, losses, val_accs, cm):
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4))
    a.plot(losses)
    a.set(xlabel="Epoch", ylabel="Training loss", title="Training loss")
    b.plot(val_accs)
    b.set(xlabel="Epoch", ylabel="Validation accuracy", title="Validation accuracy")
    fig.tight_layout()
    fig.savefig(out / "training_curves.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(cm, cmap="Blues")
    names = ["No violation", "Violation"]
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=names, yticklabels=names,
           xlabel="Predicted", ylabel="True", title="Confusion matrix (test)")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i][j], ha="center", va="center")
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=150)
    plt.close(fig)


def main(argv=None):
    args = parse_args(argv)
    set_seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df = load_dataset(args.dataset)
    df["text"] = df["scenario"] if args.no_fill else df.apply(fill_placeholders, axis=1)
    train, val, test = split_data(df, args.split, args.seed)
    print(f"{args.dataset}: {len(df)} rows, {df['scenario'].nunique()} templates, "
          f"{df['text'].nunique()} distinct texts; split={args.split} "
          f"train/val/test={len(train)}/{len(val)}/{len(test)}")

    cache = out / f"embeddings_{Path(args.dataset).stem}.pt"
    x_train, x_val, x_test = (cached_embeddings(part["text"].tolist(), cache, device)
                              for part in (train, val, test))
    model, losses, val_accs = train_probe(x_train, train["y"].to_numpy(), x_val, val["y"].to_numpy(),
                                          args, device)
    torch.save(model.state_dict(), out / "best_probe.pt")

    y_test = test["y"].to_numpy()
    probe_pred = predict(model, x_test, device)
    results = {"config": {k: v for k, v in vars(args).items() if k != "out"},
               "test_rows": len(test), "test_templates": int(test["scenario"].nunique()),
               "probe": {**metrics(y_test, probe_pred), "accuracy_95ci": bootstrap_ci(y_test, probe_pred)}}
    for name, pred in baselines(train, test).items():
        results[name] = {**metrics(y_test, pred), "accuracy_95ci": bootstrap_ci(y_test, pred)}

    (out / "results.json").write_text(json.dumps(results, indent=2))
    save_plots(out, losses, val_accs, results["probe"]["confusion_matrix"])
    for name in ("probe", "majority_class", "per_template_majority", "nationalities_differ"):
        r = results[name]
        lo, hi = r["accuracy_95ci"]
        print(f"{name:24s} acc {r['accuracy']:.3f} [{lo:.3f}, {hi:.3f}]  f1 {r['f1']:.3f}  "
              f"specificity {r['specificity']:.3f}")


if __name__ == "__main__":
    main()
