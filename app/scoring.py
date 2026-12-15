"""Step 6 — Write model outputs back to the database."""
import joblib
import pandas as pd
from sqlalchemy import text

from app.db import get_engine
from app.features import FEATURES, clean, fetch_features

THRESHOLD = 0.5  # probability above which we predict "will churn"


def risk_level(p: float) -> str:
    if p >= 0.7:
        return "high"
    if p >= 0.4:
        return "medium"
    return "low"


def get_active_model():
    """Return (run_id, algorithm, fitted pipeline) for the active model, or None."""
    with get_engine().connect() as conn:
        row = conn.execute(text(
            "SELECT run_id, algorithm, model_path FROM model_runs WHERE is_active"
        )).first()
    if row is None:
        return None
    return row.run_id, row.algorithm, joblib.load(row.model_path)


def score_and_store(run_id: int, model, df: pd.DataFrame, split_by_id: dict[str, str]) -> int:
    """Score the given (already cleaned) rows and UPSERT them into `predictions`."""
    proba = model.predict_proba(df[FEATURES])[:, 1]
    rows = [
        dict(run_id=run_id, customer_id=cid, churn_probability=round(float(p), 4),
             predicted_churn=bool(p >= THRESHOLD), risk_level=risk_level(float(p)),
             data_split=split_by_id.get(cid, "new"))
        for cid, p in zip(df["customer_id"], proba)
    ]
    with get_engine().begin() as conn:
        conn.execute(text("""
            INSERT INTO predictions (run_id, customer_id, churn_probability, predicted_churn, risk_level, data_split)
            VALUES (:run_id, :customer_id, :churn_probability, :predicted_churn, :risk_level, :data_split)
            ON CONFLICT (run_id, customer_id) DO UPDATE
               SET churn_probability = EXCLUDED.churn_probability,
                   predicted_churn   = EXCLUDED.predicted_churn,
                   risk_level        = EXCLUDED.risk_level,
                   predicted_at      = now()
        """), rows)
    return len(rows)


def score_customer(customer_id: str) -> dict:
    """Read one customer from the DB, score it with the active model, store and return the result."""
    active = get_active_model()
    if active is None:
        raise RuntimeError("No active model — run `python -m app.train` first.")
    run_id, algorithm, model = active
    df, _ = fetch_features("WHERE customer_id = %(cid)s", {"cid": customer_id})
    if df.empty:
        raise KeyError(customer_id)
    score_and_store(run_id, model, clean(df), {})
    with get_engine().connect() as conn:
        row = conn.execute(text("""
            SELECT customer_id, churn_probability, predicted_churn, risk_level, data_split, predicted_at
            FROM predictions WHERE run_id = :r AND customer_id = :c
        """), {"r": run_id, "c": customer_id}).mappings().one()
    return {**dict(row), "run_id": run_id, "algorithm": algorithm}
