"""Step 1 — Import the Kaggle Telco Customer Churn CSV into PostgreSQL.

This is the ONLY place the CSV file is touched. Everything downstream
(training, scoring, API, dashboard) reads from the database.

Usage:
    python -m app.load_data            # (re)load, replacing existing rows
    python -m app.load_data --if-empty # skip when data already loaded
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd
from sqlalchemy import text

from app.db import PROJECT_ROOT, ensure_schema, get_engine, scalar

CSV_PATH = PROJECT_ROOT / "data" / "Telco-Customer-Churn.csv"


def yes_no(value: str) -> bool:
    return str(value).strip() == "Yes"


def read_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str)
    df.columns = [c.strip() for c in df.columns]
    return df


def to_rows(df: pd.DataFrame):
    customers, services, billing, docs = [], [], [], []
    for r in df.itertuples(index=False):
        total = r.TotalCharges.strip()
        total_val = float(total) if total else None  # 11 new customers have a blank value
        customers.append(dict(
            customer_id=r.customerID, gender=r.gender, senior_citizen=r.SeniorCitizen == "1",
            partner=yes_no(r.Partner), dependents=yes_no(r.Dependents),
            tenure_months=int(r.tenure), churned=yes_no(r.Churn),
        ))
        services.append(dict(
            customer_id=r.customerID, phone_service=yes_no(r.PhoneService),
            multiple_lines=r.MultipleLines, internet_service=r.InternetService,
            online_security=r.OnlineSecurity, online_backup=r.OnlineBackup,
            device_protection=r.DeviceProtection, tech_support=r.TechSupport,
            streaming_tv=r.StreamingTV, streaming_movies=r.StreamingMovies,
        ))
        billing.append(dict(
            customer_id=r.customerID, contract_type=r.Contract,
            paperless_billing=yes_no(r.PaperlessBilling), payment_method=r.PaymentMethod,
            monthly_charges=float(r.MonthlyCharges), total_charges=total_val,
        ))
        # Nested JSON document version of the same customer (for the comparison)
        c, s, b = customers[-1], services[-1], billing[-1]
        doc = {
            "demographics": {k: c[k] for k in ("gender", "senior_citizen", "partner", "dependents")},
            "tenure_months": c["tenure_months"],
            "services": {k: v for k, v in s.items() if k != "customer_id"},
            "billing": {k: v for k, v in b.items() if k != "customer_id"},
            "churned": c["churned"],
        }
        docs.append(dict(customer_id=r.customerID, doc=json.dumps(doc)))
    return customers, services, billing, docs


def insert_sql(table: str, cols: list[str]) -> str:
    return f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join(':' + c for c in cols)})"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--if-empty", action="store_true", help="skip if customers already loaded")
    ap.add_argument("--csv", default=str(CSV_PATH))
    args = ap.parse_args()

    ensure_schema()
    existing = scalar("SELECT count(*) FROM customers")
    if args.if_empty and existing:
        print(f"[load_data] {existing} customers already in DB — skipping import.")
        return

    t0 = time.perf_counter()
    df = read_csv(Path(args.csv))
    customers, services, billing, docs = to_rows(df)

    with get_engine().begin() as conn:  # single transaction: all-or-nothing
        conn.execute(text("TRUNCATE predictions, model_runs, customers_doc, billing, services, customers RESTART IDENTITY CASCADE"))
        conn.execute(text(insert_sql("customers", list(customers[0]))), customers)
        conn.execute(text(insert_sql("services", list(services[0]))), services)
        conn.execute(text(insert_sql("billing", list(billing[0]))), billing)
        conn.execute(text("INSERT INTO customers_doc (customer_id, doc) VALUES (:customer_id, CAST(:doc AS jsonb))"), docs)
        conn.execute(text("ANALYZE customers; ANALYZE services; ANALYZE billing; ANALYZE customers_doc;"))

    print(f"[load_data] Imported {len(customers)} customers into customers/services/billing "
          f"and customers_doc in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
