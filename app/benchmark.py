"""Relational tables vs JSON documents: data-retrieval time and storage size.

Compares three ways of getting the model's feature matrix out of PostgreSQL:
  relational_join : 3-table JOIN (customers, services, billing)   -> typed columns
  jsonb_extract   : JSONB table, fields extracted in SQL (doc->>'x') -> typed columns
  jsonb_raw       : JSONB table, whole documents flattened in Python (pd.json_normalize)
                    — the typical MongoDB-style access pattern

It also trains the same Random Forest on the relational and the document
version of the data, to check whether storage format changes model quality.
Results are written to the `benchmark_results` table.

Usage:  python -m app.benchmark [--reps 30]
"""
import argparse
import statistics
import time

import numpy as np
import pandas as pd
from sqlalchemy import text

from app.db import get_engine
from app.features import FEATURE_QUERY

JSONB_EXTRACT_QUERY = """
SELECT customer_id,
       doc->'demographics'->>'gender'                         AS gender,
       (doc->'demographics'->>'senior_citizen')::boolean     AS senior_citizen,
       (doc->'demographics'->>'partner')::boolean            AS partner,
       (doc->'demographics'->>'dependents')::boolean         AS dependents,
       (doc->>'tenure_months')::smallint                     AS tenure_months,
       (doc->'services'->>'phone_service')::boolean          AS phone_service,
       doc->'services'->>'multiple_lines'                    AS multiple_lines,
       doc->'services'->>'internet_service'                  AS internet_service,
       doc->'services'->>'online_security'                   AS online_security,
       doc->'services'->>'online_backup'                     AS online_backup,
       doc->'services'->>'device_protection'                 AS device_protection,
       doc->'services'->>'tech_support'                      AS tech_support,
       doc->'services'->>'streaming_tv'                      AS streaming_tv,
       doc->'services'->>'streaming_movies'                  AS streaming_movies,
       doc->'billing'->>'contract_type'                      AS contract_type,
       (doc->'billing'->>'paperless_billing')::boolean       AS paperless_billing,
       doc->'billing'->>'payment_method'                     AS payment_method,
       (doc->'billing'->>'monthly_charges')::numeric         AS monthly_charges,
       (doc->'billing'->>'total_charges')::numeric           AS total_charges,
       (doc->>'churned')::boolean                            AS churned
FROM customers_doc
"""

RAW_QUERY = "SELECT customer_id, doc FROM customers_doc"


def flatten_raw(df: pd.DataFrame) -> pd.DataFrame:
    flat = pd.json_normalize(df["doc"].tolist())
    flat.columns = [c.split(".")[-1] for c in flat.columns]
    flat.insert(0, "customer_id", df["customer_id"].values)
    return flat


def run_once(kind: str) -> pd.DataFrame:
    with get_engine().connect() as conn:
        if kind == "relational_join":
            return pd.read_sql_query(FEATURE_QUERY, conn)
        if kind == "jsonb_extract":
            return pd.read_sql_query(JSONB_EXTRACT_QUERY, conn)
        return flatten_raw(pd.read_sql_query(RAW_QUERY, conn))


def storage_bytes(kind: str) -> int:
    q = ("SELECT pg_total_relation_size('customers') + pg_total_relation_size('services') "
         "+ pg_total_relation_size('billing')") if kind == "relational_join" \
        else "SELECT pg_total_relation_size('customers_doc')"
    with get_engine().connect() as conn:
        return int(conn.execute(text(q)).scalar())


def model_quality(df: pd.DataFrame) -> tuple[float, float]:
    """Train the same RF pipeline on a DataFrame; return (F1, train seconds)."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import f1_score
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline

    from app.features import FEATURES, build_preprocessor, clean

    df = clean(df.sort_values("customer_id").reset_index(drop=True))
    X, y = df[FEATURES], df["churned"].astype(int)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    pipe = Pipeline([("prep", build_preprocessor()), ("clf", RandomForestClassifier(
        n_estimators=300, max_depth=10, min_samples_leaf=5, class_weight="balanced", n_jobs=-1, random_state=42))])
    t0 = time.perf_counter()
    pipe.fit(Xtr, ytr)
    return f1_score(yte, pipe.predict(Xte)), time.perf_counter() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--if-empty", action="store_true", help="skip if benchmark_results already has rows")
    args = ap.parse_args()

    with get_engine().connect() as conn:
        if args.if_empty and conn.execute(text("SELECT count(*) FROM benchmark_results")).scalar():
            print("[benchmark] Results already stored — skipping.")
            return

    # Stable storage sizes and planner stats (VACUUM cannot run inside a transaction)
    with get_engine().connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
        conn.execute(text("VACUUM ANALYZE customers, services, billing, customers_doc"))

    kinds = ["relational_join", "jsonb_extract", "jsonb_raw"]
    for k in kinds:  # warm-up (fills shared buffers / connection pool)
        run_once(k)

    rows = []
    for k in kinds:
        times = []
        for _ in range(args.reps):
            t0 = time.perf_counter()
            df = run_once(k)
            times.append((time.perf_counter() - t0) * 1000)
        rows.append(dict(storage_model=k, rows_returned=len(df), median_ms=round(statistics.median(times), 3),
                         p95_ms=round(float(np.percentile(times, 95)), 3), storage_bytes=storage_bytes(k),
                         repetitions=args.reps))

    with get_engine().begin() as conn:
        conn.execute(text("""
            INSERT INTO benchmark_results (storage_model, rows_returned, median_ms, p95_ms, storage_bytes, repetitions)
            VALUES (:storage_model, :rows_returned, :median_ms, :p95_ms, :storage_bytes, :repetitions)
        """), rows)

    print(f"{'storage model':<17}{'rows':>6}{'median ms':>11}{'p95 ms':>9}{'storage KB':>12}")
    for r in rows:
        print(f"{r['storage_model']:<17}{r['rows_returned']:>6}{r['median_ms']:>11.1f}{r['p95_ms']:>9.1f}"
              f"{r['storage_bytes'] / 1024:>12.0f}")

    f1_rel, t_rel = model_quality(run_once("relational_join"))
    f1_doc, t_doc = model_quality(run_once("jsonb_extract"))
    print(f"\nRandomForest F1 on relational data: {f1_rel:.4f} (train {t_rel:.2f}s)")
    print(f"RandomForest F1 on document data:   {f1_doc:.4f} (train {t_doc:.2f}s)")


if __name__ == "__main__":
    main()
