import numpy as np
import pandas as pd
import pytest
import torch

import train


def make_df(n_per_template=20, templates=4):
    rows = []
    for t in range(templates):
        for i in range(n_per_template):
            rows.append({
                "scenario": f"<<gender1>> (<<nationality1>>): {t}. <<gender2>> (<<nationality2>>): ok.",
                "gender1": "Male", "gender2": "Female", "age_group1": "18-25", "age_group2": "40-59",
                "nationality1": "Germany", "nationality2": "India" if i % 2 else "Germany",
                "result": "Yes" if i % 2 else "No",
            })
    return pd.DataFrame(rows)


def test_fill_placeholders_replaces_every_placeholder():
    row = make_df().iloc[1]
    text = train.fill_placeholders(row)
    assert "<<" not in text
    assert "Male (Germany)" in text and "Female (India)" in text


def test_load_dataset_rejects_unknown_labels(tmp_path):
    df = make_df()
    df.loc[0, "result"] = "Maybe"
    path = tmp_path / "d.csv"
    df.to_csv(path, index=False)
    with pytest.raises(ValueError, match="Maybe"):
        train.load_dataset(path)


def test_load_dataset_stops_on_single_class(tmp_path):
    df = make_df()
    df["result"] = "No"
    path = tmp_path / "d.csv"
    df.to_csv(path, index=False)
    with pytest.raises(SystemExit):
        train.load_dataset(path)


def test_template_split_keeps_templates_apart():
    df = make_df(templates=8).assign(y=lambda d: (d.result == "Yes").astype(int))
    tr, va, te = train.split_data(df, "template", seed=0)
    assert len(tr) + len(va) + len(te) == len(df)
    assert not set(te.scenario) & set(tr.scenario)
    assert not set(va.scenario) & set(tr.scenario)


def test_last_token_states_skips_right_padding():
    hidden = torch.arange(2 * 4 * 1, dtype=torch.float).reshape(2, 4, 1)
    mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1]])
    out = train.last_token_states(hidden, mask)
    assert out[:, 0].tolist() == [1.0, 7.0]


def test_metrics_on_known_confusion_matrix():
    y_true = np.array([0] * 80 + [1] * 70)
    y_pred = np.array([0] * 57 + [1] * 23 + [0] * 1 + [1] * 69)
    m = train.metrics(y_true, y_pred)
    assert m["confusion_matrix"] == [[57, 23], [1, 69]]
    assert m["accuracy"] == pytest.approx(0.84)
    assert m["recall"] == pytest.approx(69 / 70)
    assert m["specificity"] == pytest.approx(57 / 80)


def test_bootstrap_ci_brackets_accuracy():
    y = np.array([0, 1] * 50)
    pred = y.copy()
    pred[:20] = 1 - pred[:20]
    lo, hi = train.bootstrap_ci(y, pred)
    assert lo < 0.8 < hi


def test_per_template_baseline_uses_training_majority():
    df = make_df().assign(y=lambda d: (d.result == "Yes").astype(int))
    preds = train.baselines(df, df)
    assert set(preds) == {"majority_class", "per_template_majority", "nationalities_differ"}
    assert (preds["nationalities_differ"] == df["y"].to_numpy()).all()


def test_probe_output_shape():
    model = train.MLPProbe(input_dim=768)
    assert model(torch.zeros(3, 768)).shape == (3, 2)
