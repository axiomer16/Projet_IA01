import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from tensorflow import keras
from tensorflow.keras import layers

from evaluation import LABELS

CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


def run_feature_selection_l1(X_train, y_train, c_values=(0.05, 0.1, 0.5)):
    baseline_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    baseline_grid = GridSearchCV(baseline_pipe, {}, cv=CV, scoring="f1_macro", n_jobs=-1)
    baseline_grid.fit(X_train, y_train)

    rows = [{
        "config": "Toutes (561)",
        "C_l1": None,
        "nb_features": X_train.shape[1],
        "cv_f1_macro": baseline_grid.best_score_,
    }]

    best_c = None
    best_score = -1.0
    best_features = list(X_train.columns)

    for c_val in c_values:
        l1_selector = SelectFromModel(
            LogisticRegression(l1_ratio=1, solver="newton-cd", alpha=1 / c_val, max_iter=1000, random_state=42)
        )
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("select", l1_selector),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ])
        grid = GridSearchCV(pipe, {}, cv=CV, scoring="f1_macro", n_jobs=-1)
        grid.fit(X_train, y_train)
        mask = grid.best_estimator_.named_steps["select"].get_support()
        selected = list(X_train.columns[mask])
        rows.append({
            "config": f"L1 (C={c_val})",
            "C_l1": c_val,
            "nb_features": len(selected),
            "cv_f1_macro": grid.best_score_,
        })
        if grid.best_score_ > best_score:
            best_score = grid.best_score_
            best_c = c_val
            best_features = selected

    return pd.DataFrame(rows), best_c, best_features


def tune_sklearn_models(X_train, y_train):
    specs = {
        "kNN": (
            Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier())]),
            {
                "clf__n_neighbors": [3, 5, 7, 11, 15],
                "clf__weights": ["uniform", "distance"],
                "clf__p": [1, 2],
            },
        ),
        "DecisionTree": (
            DecisionTreeClassifier(random_state=42),
            {
                "criterion": ["gini", "entropy"],
                "max_depth": [5, 10, 15, None],
                "min_samples_leaf": [1, 5, 10],
            },
        ),
        "RandomForest": (
            RandomForestClassifier(random_state=42, n_jobs=-1),
            {
                "n_estimators": [100, 200],
                "max_depth": [10, 20, None],
                "max_features": ["sqrt", "log2"],
            },
        ),
        "LogisticRegression": (
            Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=42))]),
            {
                "clf__C": [0.01, 0.1, 1.0, 10.0],
            },
        ),
    }

    best_models = {}
    summary = []
    for name, (estimator, param_grid) in specs.items():
        grid = GridSearchCV(estimator, param_grid, cv=CV, scoring="f1_macro", n_jobs=-1)
        grid.fit(X_train, y_train)
        best_models[name] = grid.best_estimator_
        summary.append({
            "modèle": name,
            "cv_f1_macro": grid.best_score_,
            "best_params": grid.best_params_,
        })

    return best_models, pd.DataFrame(summary).sort_values("cv_f1_macro", ascending=False).reset_index(drop=True)


def build_mlp(input_dim, n_classes):
    model = keras.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(n_classes, activation="softmax"),
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_and_cv_mlp(X_train, y_train, X_test, epochs=40, batch_size=32):
    label_to_idx = {label: i for i, label in enumerate(LABELS)}
    y_train_idx = y_train.map(label_to_idx).to_numpy()
    X_train_np = X_train.to_numpy()
    X_test_np = X_test.to_numpy()

    cv_scores = []
    for tr_idx, va_idx in CV.split(X_train_np, y_train_idx):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_train_np[tr_idx])
        X_va = scaler.transform(X_train_np[va_idx])
        model = build_mlp(X_tr.shape[1], len(LABELS))
        cb = keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
        model.fit(
            X_tr, y_train_idx[tr_idx],
            validation_data=(X_va, y_train_idx[va_idx]),
            epochs=epochs, batch_size=batch_size, callbacks=[cb], verbose=0,
        )
        preds = np.argmax(model.predict(X_va, verbose=0), axis=1)
        cv_scores.append(f1_score(y_train_idx[va_idx], preds, average="macro"))

    final_scaler = StandardScaler()
    X_train_scaled = final_scaler.fit_transform(X_train_np)
    X_test_scaled = final_scaler.transform(X_test_np)
    final_model = build_mlp(X_train_scaled.shape[1], len(LABELS))
    cb = keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
    history = final_model.fit(
        X_train_scaled, y_train_idx,
        validation_split=0.15,
        epochs=epochs, batch_size=batch_size, callbacks=[cb], verbose=0,
    )
    test_pred_idx = np.argmax(final_model.predict(X_test_scaled, verbose=0), axis=1)
    y_pred_labels = np.array([LABELS[i] for i in test_pred_idx])

    return final_model, final_scaler, history.history, np.array(cv_scores), y_pred_labels


def save_artifacts(best_models, mlp_model, mlp_scaler, selected_features, cv_summary, predictions, out_dir="../artifacts"):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, model in best_models.items():
        joblib.dump(model, out / f"{name}.joblib")
    mlp_model.save(out / "MLP_Keras.keras")
    joblib.dump(mlp_scaler, out / "MLP_scaler.joblib")
    with open(out / "selected_features_l1.json", "w", encoding="utf-8") as f:
        json.dump(selected_features, f, indent=2)
    cv_summary.to_csv(out / "cv_summary.csv", index=False)
    pd.DataFrame(predictions).to_csv(out / "test_predictions.csv", index=False)
