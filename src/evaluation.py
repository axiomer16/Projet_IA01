import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import KFold, cross_val_score

LABELS = ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS", "SITTING", "STANDING", "LAYING"]


def load_data(data_dir="../data"):
    train = pd.read_csv(data_dir + "/train.csv")
    test = pd.read_csv(data_dir + "/test.csv")
    # subject n'est pas une caractéristique
    cols = ["subject", "Activity"]
    return train.drop(columns=cols), train["Activity"], test.drop(columns=cols), test["Activity"]


def evaluate(y_test, y_pred, name="Modèle", plot=True, ax=None, verbose=True):
    # marche avec n'importe quel modèle (sklearn ou keras), il suffit des prédictions
    per_class = pd.DataFrame({
        "precision": precision_score(y_test, y_pred, labels=LABELS, average=None, zero_division=0),
        "recall": recall_score(y_test, y_pred, labels=LABELS, average=None, zero_division=0),
        "f1-score": f1_score(y_test, y_pred, labels=LABELS, average=None, zero_division=0),
    }, index=LABELS)

    res = {
        "name": name,
        "accuracy": accuracy_score(y_test, y_pred),
        "f1_macro": f1_score(y_test, y_pred, average="macro"),
        "precision_macro": per_class["precision"].mean(),
        "recall_macro": per_class["recall"].mean(),
        "per_class": per_class,
        "y_pred": y_pred,
    }

    if verbose:
        print(f"=== {name} ===")
        print(f"Accuracy : {res['accuracy']:.4f} | F1 macro : {res['f1_macro']:.4f}")
        print(per_class.round(3))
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


def compare_models(models, X_train, y_train, X_test, y_test, cv=None, plot=True):
    if cv is None:
        cv = KFold(n_splits=5, shuffle=True, random_state=42)

    rows, cv_results, details = [], {}, {}
    for name, model in models.items():
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1_macro", n_jobs=-1)
        cv_results[name] = scores

        model.fit(X_train, y_train)
        res = evaluate(y_test, model.predict(X_test), name=name, plot=plot)
        details[name] = res
        rows.append({"modèle": name, "cv_f1_macro": scores.mean(), "cv_std": scores.std(),
                     "test_accuracy": res["accuracy"],
                     "test_precision_macro": res["precision_macro"],
                     "test_recall_macro": res["recall_macro"],
                     "test_f1_macro": res["f1_macro"]})

    if plot:
        plt.figure(figsize=(10, 4))
        plt.boxplot(list(cv_results.values()), tick_labels=list(cv_results.keys()), vert=False)
        plt.xlabel("F1 macro (validation croisée)")
        plt.title("Comparaison des modèles")
        plt.grid()

    # on trie sur la CV, pas sur le test
    table = pd.DataFrame(rows).sort_values("cv_f1_macro", ascending=False).reset_index(drop=True)
    return table, details


def per_class_f1_table(details):
    return pd.DataFrame({name: r["per_class"]["f1-score"] for name, r in details.items()})


def undersample_class(X, y, cls="LAYING", keep_frac=0.25, random_state=42):
    # uniquement sur le train !
    train = X.copy()
    train["Activity"] = y
    autres = train[train["Activity"] != cls]
    reduite = train[train["Activity"] == cls].sample(frac=keep_frac, random_state=random_state)
    train = pd.concat([autres, reduite])
    return train.drop(columns="Activity"), train["Activity"]


def imbalance_experiment(model, X_train, y_train, X_test, y_test, cls="LAYING", keep_frac=0.25,
                         random_state=42, plot=True, verbose=True):
    X_red, y_red = undersample_class(X_train, y_train, cls, keep_frac, random_state)
    if verbose:
        print(f"{cls} dans le train : {(y_train == cls).sum()} -> {(y_red == cls).sum()}")

    if plot:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    else:
        axes = [None, None]

    model.fit(X_train, y_train)
    before = evaluate(y_test, model.predict(X_test), name="Train équilibré",
                      plot=plot, ax=axes[0], verbose=verbose)
    model.fit(X_red, y_red)
    after = evaluate(y_test, model.predict(X_test),
                     name=f"Train déséquilibré ({int(keep_frac * 100)} % de {cls})",
                     plot=plot, ax=axes[1], verbose=verbose)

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
