# Customer Churn Prediction — PostgreSQL ⇄ Machine Learning

A churn classifier that works **inside a database workflow**: data lives in PostgreSQL, the model
pulls its training data with SQL, and every result (metrics, predictions, benchmark timings) is
written back to PostgreSQL and served from there by a FastAPI dashboard.

- **Dataset:** [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (Kaggle, 7,043 customers, 21 columns)
- **Database:** PostgreSQL 16
- **Models:** Logistic Regression, Random Forest, k-Nearest Neighbours (scikit-learn); the best F1 is deployed
- **Serving:** FastAPI REST API + HTML dashboard on port 8000

![Architecture](docs/architecture.png)

## Two-way data flow

| Direction | What happens | Where |
|---|---|---|
| CSV → DB (once) | Kaggle CSV is imported into `customers`, `services`, `billing` (+ JSONB copy in `customers_doc`) | `app/load_data.py` |
| **DB → model** | Model reads features with SQL from the view `v_customer_features` (3-table JOIN). No CSV involved. | `app/features.py` |
| **Model → DB** | Each training run's metrics → `model_runs`; a probability + risk level for every customer → `predictions` | `app/train.py`, `app/scoring.py` |
| DB → user | Dashboard and API read only from the DB (`v_active_predictions`) | `app/api.py` |
| User → DB → model → DB | `POST /api/customers` inserts a new customer, scores it and stores the prediction | `app/api.py` |

## Project structure

```
churn-db-ml/
├── docker-compose.yml        # db (postgres:16-alpine) + app (python:3.13-slim)
├── Dockerfile
├── requirements.txt          # pinned versions
├── .env.example
├── data/Telco-Customer-Churn.csv
├── db/init/01_schema.sql     # tables, indexes, views (auto-run by postgres on first start)
├── app/
│   ├── db.py                 # SQLAlchemy engine, DATABASE_URL
│   ├── load_data.py          # step 1: import CSV -> PostgreSQL
│   ├── features.py           # steps 2–3: SQL retrieval + preprocessing
│   ├── train.py              # steps 4–5: train/test 3 models, store metrics
│   ├── scoring.py            # step 6: write predictions back to DB
│   ├── benchmark.py          # relational vs JSONB retrieval comparison
│   ├── api.py                # FastAPI endpoints + dashboard
│   └── templates/dashboard.html
├── scripts/entrypoint.sh     # container start-up sequence
├── models/                   # saved model files (*.joblib)
└── docs/                     # architecture + ER diagrams, dashboard screenshot, report
```

## Quick start with Docker (recommended)

Requirements: Docker Desktop / Docker Engine 24+ with Compose v2.

```bash
git clone <your-repo-url> churn-db-ml
cd churn-db-ml
docker compose up --build
```

On first start the app container automatically:
1. imports the CSV into PostgreSQL (`python -m app.load_data --if-empty`)
2. trains the three models and writes metrics + 7,043 predictions back (`python -m app.train --if-no-model`)
3. runs the relational-vs-JSONB benchmark (`python -m app.benchmark --if-empty`)
4. starts the API at **http://localhost:8000** (Swagger UI at **http://localhost:8000/docs**)

Useful commands:

```bash
docker compose exec app python -m app.train          # retrain (creates new model_runs rows)
docker compose exec app python -m app.benchmark      # rerun the benchmark
docker compose exec db psql -U churn -d churn_db     # open a SQL shell
docker compose down -v                               # stop and delete all data
```

## Running locally without Docker

Requirements: Python 3.11+ and PostgreSQL 14+ running on `localhost:5432`.

```bash
# 1. create database and user
psql -U postgres -c "CREATE USER churn WITH PASSWORD 'churn';"
psql -U postgres -c "CREATE DATABASE churn_db OWNER churn;"

# 2. install dependencies
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. run the pipeline (schema is created automatically)
export DATABASE_URL=postgresql+psycopg://churn:churn@localhost:5432/churn_db   # Windows: set DATABASE_URL=...
python -m app.load_data
python -m app.train
python -m app.benchmark
uvicorn app.api:app --port 8000
```

## API

| Method | Path | Description |
|---|---|---|
| GET | `/` | Dashboard (metrics, risk distribution, top-risk customers, new-customer form) |
| GET | `/api/health` | Row count + active model |
| GET | `/api/models` | All training runs from `model_runs` |
| GET | `/api/predictions?risk=high&limit=50` | Stored predictions of the active model |
| GET | `/api/customers/{id}/prediction` | Stored prediction for one customer |
| POST | `/api/customers` | Insert a new customer → score → store → return prediction |
| POST | `/api/customers/{id}/score` | Re-score an existing customer with the active model |
| GET | `/api/benchmarks` | Results of the storage-model benchmark |

Example:

```bash
curl -X POST http://localhost:8000/api/customers -H "Content-Type: application/json" \
  -d '{"customer_id":"NEW-0001","tenure_months":2,"contract_type":"Month-to-month","internet_service":"Fiber optic","monthly_charges":90}'
# {"customer_id":"NEW-0001","churn_probability":0.8746,"predicted_churn":true,"risk_level":"high",...}
```

## Results (test set, 1,409 customers)

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.740 | 0.506 | 0.786 | 0.616 | 0.843 |
| **Random Forest (deployed)** | **0.763** | **0.537** | **0.770** | **0.633** | **0.847** |
| kNN (k = 25) | 0.790 | 0.615 | 0.559 | 0.585 | 0.818 |

Relational vs document retrieval of all 7,043 feature rows (median of 30 runs):

| Storage model | Median | Storage |
|---|---|---|
| Relational 3-table JOIN | ~43 ms | 2.9 MB |
| JSONB, fields extracted in SQL | ~49 ms | 8.5 MB |
| JSONB, raw documents flattened in Python | ~184 ms | 8.5 MB |

Timings depend on hardware; rerun `python -m app.benchmark` to reproduce.

## Useful SQL

```sql
-- Active model's metrics
SELECT algorithm, accuracy, precision_score, recall, f1_score FROM model_runs WHERE is_active;

-- 10 customers most likely to churn
SELECT customer_id, churn_probability, contract_type FROM v_active_predictions
ORDER BY churn_probability DESC LIMIT 10;

-- How well do risk levels match reality?
SELECT risk_level, count(*), round(100.0 * avg(actual_churn::int), 1) AS actual_churn_pct
FROM v_active_predictions WHERE actual_churn IS NOT NULL GROUP BY risk_level;
```
