"""REST API + dashboard. Every response is read from PostgreSQL.

Run:  uvicorn app.api:app --host 0.0.0.0 --port 8000
Docs: http://localhost:8000/docs
"""
import json
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from app.db import get_engine
from app.scoring import score_customer

app = FastAPI(title="Churn Prediction — PostgreSQL + ML", version="1.0.0")
templates = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))

YesNo = Literal["Yes", "No"]
Svc = Literal["Yes", "No", "No internet service"]


class NewCustomer(BaseModel):
    customer_id: str = Field(..., max_length=20, examples=["NEW-0001"])
    gender: Literal["Male", "Female"] = "Female"
    senior_citizen: bool = False
    partner: bool = False
    dependents: bool = False
    tenure_months: int = Field(1, ge=0, le=100)
    phone_service: bool = True
    multiple_lines: Literal["Yes", "No", "No phone service"] = "No"
    internet_service: Literal["DSL", "Fiber optic", "No"] = "Fiber optic"
    online_security: Svc = "No"
    online_backup: Svc = "No"
    device_protection: Svc = "No"
    tech_support: Svc = "No"
    streaming_tv: Svc = "No"
    streaming_movies: Svc = "No"
    contract_type: Literal["Month-to-month", "One year", "Two year"] = "Month-to-month"
    paperless_billing: bool = True
    payment_method: Literal["Electronic check", "Mailed check", "Bank transfer (automatic)",
                            "Credit card (automatic)"] = "Electronic check"
    monthly_charges: float = Field(70.0, ge=0)
    total_charges: float | None = Field(None, ge=0)


def rows(sql: str, **params) -> list[dict]:
    with get_engine().connect() as conn:
        return [dict(r) for r in conn.execute(text(sql), params).mappings()]


def active_model() -> dict | None:
    r = rows("""SELECT run_id, algorithm, accuracy, precision_score, recall, f1_score, roc_auc, error_rate,
                       confusion, train_rows, test_rows, created_at FROM model_runs WHERE is_active""")
    return r[0] if r else None


@app.get("/", response_class=HTMLResponse)
def dashboard(request: Request):
    ctx = dict(
        model=active_model(),
        runs=rows("SELECT run_id, algorithm, accuracy, precision_score, recall, f1_score, roc_auc, train_seconds, "
                  "is_active FROM model_runs ORDER BY run_id DESC LIMIT 12"),
        risk=rows("SELECT risk_level, count(*) AS n, round(avg(churn_probability)::numeric, 3) AS avg_p "
                  "FROM v_active_predictions GROUP BY risk_level "
                  "ORDER BY array_position(ARRAY['high','medium','low']::varchar[], risk_level)"),
        by_contract=rows("SELECT contract_type, count(*) AS n, "
                         "round(100.0 * avg(predicted_churn::int), 1) AS pct_pred, "
                         "round(100.0 * avg(actual_churn::int), 1) AS pct_actual "
                         "FROM v_active_predictions GROUP BY contract_type ORDER BY pct_pred DESC"),
        top=rows("SELECT customer_id, churn_probability, risk_level, contract_type, tenure_months, "
                 "monthly_charges, actual_churn, data_split FROM v_active_predictions "
                 "WHERE data_split <> 'train' ORDER BY churn_probability DESC LIMIT 15"),
        recent_new=rows("SELECT customer_id, churn_probability, risk_level, predicted_at FROM v_active_predictions "
                        "WHERE data_split = 'new' ORDER BY predicted_at DESC LIMIT 10"),
        bench=rows("SELECT DISTINCT ON (storage_model) storage_model, median_ms, p95_ms, storage_bytes "
                   "FROM benchmark_results ORDER BY storage_model, created_at DESC"),
    )
    if ctx["model"]:
        ctx["model"]["confusion"] = ctx["model"]["confusion"] if isinstance(ctx["model"]["confusion"], dict) \
            else json.loads(ctx["model"]["confusion"])
    return templates.TemplateResponse(request, "dashboard.html", ctx)


@app.get("/api/health")
def health():
    return {"status": "ok", "customers": rows("SELECT count(*) AS n FROM customers")[0]["n"],
            "active_model": active_model()}


@app.get("/api/models")
def list_models():
    return rows("SELECT * FROM model_runs ORDER BY run_id DESC")


@app.get("/api/predictions")
def list_predictions(risk: Literal["low", "medium", "high"] | None = None,
                     limit: int = Query(50, ge=1, le=1000)):
    sql = "SELECT * FROM v_active_predictions"
    if risk:
        sql += " WHERE risk_level = :risk"
    return rows(sql + " ORDER BY churn_probability DESC LIMIT :limit", risk=risk, limit=limit)


@app.get("/api/customers/{customer_id}/prediction")
def get_prediction(customer_id: str):
    r = rows("SELECT * FROM v_active_predictions WHERE customer_id = :c", c=customer_id)
    if not r:
        raise HTTPException(404, "No prediction for this customer (unknown id or not scored yet)")
    return r[0]


@app.post("/api/customers/{customer_id}/score")
def rescore(customer_id: str):
    try:
        return score_customer(customer_id)
    except KeyError:
        raise HTTPException(404, "Customer not found")
    except RuntimeError as e:
        raise HTTPException(409, str(e))


@app.post("/api/customers", status_code=201)
def create_customer(c: NewCustomer):
    """Insert a new (unlabeled) customer, score it with the active model, store and return the prediction."""
    d = c.model_dump()
    if d["total_charges"] is None:
        d["total_charges"] = round(d["monthly_charges"] * d["tenure_months"], 2)
    doc = {
        "demographics": {k: d[k] for k in ("gender", "senior_citizen", "partner", "dependents")},
        "tenure_months": d["tenure_months"],
        "services": {k: d[k] for k in ("phone_service", "multiple_lines", "internet_service", "online_security",
                                       "online_backup", "device_protection", "tech_support", "streaming_tv",
                                       "streaming_movies")},
        "billing": {k: d[k] for k in ("contract_type", "paperless_billing", "payment_method",
                                      "monthly_charges", "total_charges")},
        "churned": None,
    }
    try:
        with get_engine().begin() as conn:
            conn.execute(text("""INSERT INTO customers (customer_id, gender, senior_citizen, partner, dependents,
                                 tenure_months, churned) VALUES (:customer_id, :gender, :senior_citizen, :partner,
                                 :dependents, :tenure_months, NULL)"""), d)
            conn.execute(text("""INSERT INTO services (customer_id, phone_service, multiple_lines, internet_service,
                                 online_security, online_backup, device_protection, tech_support, streaming_tv,
                                 streaming_movies) VALUES (:customer_id, :phone_service, :multiple_lines,
                                 :internet_service, :online_security, :online_backup, :device_protection,
                                 :tech_support, :streaming_tv, :streaming_movies)"""), d)
            conn.execute(text("""INSERT INTO billing (customer_id, contract_type, paperless_billing, payment_method,
                                 monthly_charges, total_charges) VALUES (:customer_id, :contract_type,
                                 :paperless_billing, :payment_method, :monthly_charges, :total_charges)"""), d)
            conn.execute(text("INSERT INTO customers_doc (customer_id, doc) VALUES (:c, CAST(:doc AS jsonb))"),
                         {"c": d["customer_id"], "doc": json.dumps(doc)})
    except IntegrityError:
        raise HTTPException(409, f"Customer {d['customer_id']} already exists")
    try:
        return score_customer(d["customer_id"])
    except RuntimeError as e:
        raise HTTPException(409, str(e))


@app.get("/api/benchmarks")
def benchmarks():
    return rows("SELECT * FROM benchmark_results ORDER BY created_at DESC, storage_model")
