from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import GroupKFold, cross_validate

LABELS = ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS", "SITTING", "STANDING", "LAYING"]
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_data(data_dir=DATA_DIR):
    train = pd.read_csv(Path(data_dir) / "train.csv")
    test = pd.read_csv(Path(data_dir) / "test.csv")
    cols = ["subject", "Activity"]
    # subject sert juste pour la CV par sujet
    return (train.drop(columns=cols), train["Activity"], train["subject"],
            test.drop(columns=cols), test["Activity"])


def evaluate(model, X_test, y_test, name="Modèle", plot=True, ax=None):
    # model doit déjà être entraîné
    y_pred = model.predict(X_test)
    report = pd.DataFrame(classification_report(y_test, y_pred, labels=LABELS,
                                                output_dict=True, zero_division=0)).T
    per_class = report.loc[LABELS, ["precision", "recall", "f1-score", "support"]]

    res = {
        "name": name,
        "accuracy": accuracy_score(y_test, y_pred),
        "f1_macro": f1_score(y_test, y_pred, average="macro"),
        "precision_macro": report.loc["macro avg", "precision"],
        "recall_macro": report.loc["macro avg", "recall"],
        "per_class": per_class,
        "y_pred": y_pred,
    }

    print(f"=== {name} ===")
    print(f"Accuracy : {res['accuracy']:.4f} | F1 macro : {res['f1_macro']:.4f}")
    print(per_class.round(3).to_string())
    if plot:
        plot_confusion(y_test, y_pred, title=name, ax=ax)
    return res


def plot_confusion(y_true, y_pred, title="", normalize="true", ax=None):
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, labels=LABELS, normalize=normalize,
        values_format=".2f" if normalize else "d", cmap="Blues",
        xticks_rotation=45, colorbar=False, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Classe réelle")
    plt.tight_layout()
    return ax


def top_confusions(y_true, y_pred, n=5):
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    rows = []
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            if i != j and cm[i, j] > 0:
                rows.append({"réel": LABELS[i], "prédit": LABELS[j], "nb": cm[i, j],
                             "% de la classe réelle": 100 * cm[i, j] / cm[i].sum()})
    if not rows:
        return pd.DataFrame(columns=["réel", "prédit", "nb", "% de la classe réelle"])
    return pd.DataFrame(rows).sort_values("nb", ascending=False).head(n).reset_index(drop=True)


def cv_scores(model, X_train, y_train, groups, n_splits=5):
    # GroupKFold pour qu'un même sujet ne soit pas dans train et validation en même temps
    cv = cross_validate(clone(model), X_train, y_train, groups=groups,
                        cv=GroupKFold(n_splits=n_splits),
                        scoring={"accuracy": "accuracy", "f1_macro": "f1_macro"}, n_jobs=-1)
    return {
        "cv_accuracy": cv["test_accuracy"].mean(),
        "cv_f1_macro": cv["test_f1_macro"].mean(),
        "cv_f1_macro_std": cv["test_f1_macro"].std(),
        "fit_time_s": cv["fit_time"].mean(),
    }


def compare_models(models, X_train, y_train, groups, X_test, y_test, n_splits=5, plot=True):
    rows, fitted, details = [], {}, {}
    for name, model in models.items():
        cv = cv_scores(model, X_train, y_train, groups, n_splits)
        m = clone(model).fit(X_train, y_train)
        res = evaluate(m, X_test, y_test, name=name, plot=plot)
        fitted[name], details[name] = m, res
        rows.append({"modèle": name, **cv,
                     "test_accuracy": res["accuracy"], "test_f1_macro": res["f1_macro"]})
    # on trie sur la CV, pas sur le test
    table = pd.DataFrame(rows).sort_values("cv_f1_macro", ascending=False).reset_index(drop=True)
    return table, fitted, details


def per_class_f1_table(details):
    return pd.DataFrame({name: r["per_class"]["f1-score"] for name, r in details.items()})


def undersample_class(X, y, cls="LAYING", keep_frac=0.25, random_state=42):
    # uniquement sur le train !
    rng = np.random.default_rng(random_state)
    idx = np.flatnonzero(y.to_numpy() == cls)
    n_keep = int(round(keep_frac * len(idx)))
    drop = rng.choice(idx, size=len(idx) - n_keep, replace=False)
    mask = np.ones(len(y), dtype=bool)
    mask[drop] = False
    return X[mask], y[mask]


def imbalance_experiment(model, X_train, y_train, X_test, y_test, cls="LAYING", keep_frac=0.25,
                         random_state=42, plot=True):
    X_red, y_red = undersample_class(X_train, y_train, cls, keep_frac, random_state)
    print(f"{cls} dans le train : {(y_train == cls).sum()} -> {(y_red == cls).sum()}")

    axes = plt.subplots(1, 2, figsize=(14, 6))[1] if plot else [None, None]
    before = evaluate(clone(model).fit(X_train, y_train), X_test, y_test,
                      name="Train équilibré", plot=plot, ax=axes[0])
    after = evaluate(clone(model).fit(X_red, y_red), X_test, y_test,
                     name=f"Train déséquilibré ({int(keep_frac * 100)} % de {cls})",
                     plot=plot, ax=axes[1])

    summary = pd.DataFrame({"avant": [before["accuracy"], before["f1_macro"]],
                            "après": [after["accuracy"], after["f1_macro"]]},
                           index=["accuracy", "f1_macro"])
    summary["écart"] = summary["après"] - summary["avant"]

    per_class = pd.DataFrame({
        "rappel avant": before["per_class"]["recall"],
        "rappel après": after["per_class"]["recall"],
        "F1 avant": before["per_class"]["f1-score"],
        "F1 après": after["per_class"]["f1-score"],
    })
    per_class["écart F1"] = per_class["F1 après"] - per_class["F1 avant"]
    return summary, per_class
