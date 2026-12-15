"""Steps 2–6 — Query the DB, preprocess, train & test models, store results back.

Trains three algorithms on the same SQL-retrieved data, records every run in
`model_runs`, marks the best one (by F1) as active, then scores every customer
with it and writes the predictions into the `predictions` table.

Usage:
    python -m app.train                 # train + score
    python -m app.train --if-no-model   # skip if an active model already exists
"""
import argparse
import json
import time

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sqlalchemy import text

from app.db import MODEL_DIR, ensure_schema, get_engine, scalar
from app.features import FEATURES, build_preprocessor, clean, fetch_features
from app.scoring import score_and_store

RANDOM_STATE = 42

CANDIDATES = {
    "LogisticRegression": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE),
    "RandomForest": RandomForestClassifier(
        n_estimators=300, max_depth=10, min_samples_leaf=5,
        class_weight="balanced", n_jobs=-1, random_state=RANDOM_STATE),
    "kNN": KNeighborsClassifier(n_neighbors=25, weights="distance"),
}


def evaluate(model, X_test, y_test) -> dict:
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    acc = accuracy_score(y_test, pred)
    return dict(
        accuracy=acc, precision_score=precision_score(y_test, pred), recall=recall_score(y_test, pred),
        f1_score=f1_score(y_test, pred), roc_auc=roc_auc_score(y_test, proba), error_rate=1 - acc,
        confusion=dict(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp)),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--if-no-model", action="store_true")
    args = ap.parse_args()

    ensure_schema()
    if args.if_no_model and scalar("SELECT count(*) FROM model_runs WHERE is_active"):
        print("[train] Active model already exists — skipping training.")
        return

    # --- 2. Retrieve training data directly from PostgreSQL (no CSV) ---
    raw, query_s = fetch_features("WHERE churned IS NOT NULL")
    print(f"[train] Pulled {len(raw)} labeled rows from v_customer_features in {query_s*1000:.1f} ms")

    # --- 3. Preprocess ---
    df = clean(raw)
    X, y = df[FEATURES], df["churned"].astype(int)
    X_train, X_test, y_train, y_test, id_train, id_test = train_test_split(
        X, y, df["customer_id"], test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    print(f"[train] Train/test split: {len(X_train)} / {len(X_test)} (churn rate {y.mean():.1%})")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    # --- 4 & 5. Train and test each algorithm, log every run in model_runs ---
    for name, estimator in CANDIDATES.items():
        pipe = Pipeline([("prep", build_preprocessor()), ("clf", estimator)])
        t0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        train_s = time.perf_counter() - t0
        m = evaluate(pipe, X_test, y_test)

        with get_engine().begin() as conn:
            run_id = conn.execute(text("""
                INSERT INTO model_runs (algorithm, params, train_rows, test_rows, accuracy, precision_score,
                    recall, f1_score, roc_auc, error_rate, confusion, query_seconds, train_seconds, model_path)
                VALUES (:algorithm, CAST(:params AS jsonb), :train_rows, :test_rows, :accuracy, :precision_score,
                    :recall, :f1_score, :roc_auc, :error_rate, CAST(:confusion AS jsonb), :query_s, :train_s, '')
                RETURNING run_id
            """), dict(algorithm=name, params=json.dumps(estimator.get_params(), default=str),
                       train_rows=len(X_train), test_rows=len(X_test), query_s=query_s, train_s=train_s,
                       **{k: (json.dumps(v) if k == "confusion" else round(float(v), 4)) for k, v in m.items()})
            ).scalar_one()
            path = MODEL_DIR / f"run_{run_id}_{name}.joblib"
            joblib.dump(pipe, path)
            conn.execute(text("UPDATE model_runs SET model_path = :p WHERE run_id = :r"), {"p": str(path), "r": run_id})

        results.append((m["f1_score"], run_id, name, pipe))
        print(f"[train] run {run_id:>3} {name:<18} acc={m['accuracy']:.3f} prec={m['precision_score']:.3f} "
              f"rec={m['recall']:.3f} f1={m['f1_score']:.3f} auc={m['roc_auc']:.3f} ({train_s:.2f}s)")

    # --- Activate the best model (highest F1) ---
    _, best_run, best_name, best_model = max(results, key=lambda r: r[0])
    with get_engine().begin() as conn:
        conn.execute(text("UPDATE model_runs SET is_active = FALSE WHERE is_active"))
        conn.execute(text("UPDATE model_runs SET is_active = TRUE WHERE run_id = :r"), {"r": best_run})
    print(f"[train] Active model -> run {best_run} ({best_name})")

    # --- 6. Score ALL customers with the active model and write back to the DB ---
    all_rows, _ = fetch_features()
    split = {**{c: "train" for c in id_train}, **{c: "test" for c in id_test}}
    n = score_and_store(best_run, best_model, clean(all_rows), split)
    print(f"[train] Wrote {n} predictions to table `predictions` (run {best_run})")


if __name__ == "__main__":
    main()
