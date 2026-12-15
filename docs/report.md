# Customer Churn Prediction with PostgreSQL and Machine Learning

**Course:** [Course Name]
**Project:** Database and Machine Learning Integration
**Student:** [Your Name] — [Student Number]
**Repository:** [GitHub URL] · **Demo video:** [Video URL] · **Medium:** [Medium URL]

---

## Abstract

This project builds a customer churn prediction system in which a machine learning model works directly with a relational database, rather than with exported files. The public Telco Customer Churn dataset (7,043 customers) was imported into **PostgreSQL 16** and split into three normalized tables. A Python application retrieves the training data with a SQL query on a join view, preprocesses it (cleaning, one-hot encoding, z-score normalization), and trains three classifiers: Logistic Regression, Random Forest and k-Nearest Neighbours. Every training run is recorded in a `model_runs` table. The model with the best F1-score is marked as active, and its churn probability and risk level for each customer are written back to a `predictions` table. A FastAPI service reads these tables to serve a dashboard and REST endpoints. It can also insert a new customer, score it on demand and store the result, completing a two-way data flow between the database and the model.

The mechanism examined is **the integration of the database into the ML lifecycle**: retrieval for training, persistence of model metadata and metrics, and write-back of predictions for downstream use. A secondary question compares relational storage with JSON document storage (PostgreSQL JSONB) for feeding the model.

**Key findings.** Random Forest achieved the best balance on the held-out test set: accuracy 0.763, precision 0.537, recall 0.770, F1 0.633 and ROC AUC 0.847. The stored risk levels separate customers well: 73.3% of customers labelled *high* risk actually churned, against 3.5% of those labelled *low*. Retrieving the feature matrix from the normalized relational schema took about 43 ms (median), compared with 49 ms when the same fields were extracted from JSONB documents in SQL and 184 ms when whole documents were flattened in Python. The relational tables also used about one third of the storage. Model quality was identical for both storage formats (F1 0.633), so the data structure affects processing cost but not predictive performance.

---

## 1. Introduction

### 1.1 Problem definition

Customer churn means customers ending their subscription. It is one of the most expensive problems for subscription businesses such as telecom operators, because acquiring a new customer usually costs several times more than keeping an existing one [12]. If a company can identify customers who are likely to leave, it can target them with retention offers before they go. This is a binary classification problem: given a customer's demographics, subscribed services and billing information, predict whether the customer will churn.

In practice, churn prediction is not a one-off notebook exercise. Customer data already lives in an operational database, predictions must be available to other systems (CRM, call-centre tools, dashboards), and models are retrained as new data arrives. This project therefore treats the database as the centre of the system. The model reads from it, writes to it, and is served from it.

### 1.2 Why PostgreSQL

PostgreSQL was chosen for four reasons:

- **The data is naturally tabular and strongly typed.** Every customer has the same fixed set of attributes, which fits a relational schema with constraints well.
- **It offers both relational and document storage in one engine.** The `JSONB` type [2] lets the project compare a relational design with a document design (as in MongoDB) without introducing a second database system, so the comparison isolates the data structure rather than the engine.
- **Integrity features** (foreign keys, CHECK constraints, transactions, partial unique indexes) protect the model's output tables. For example, they guarantee that only one model can be active at a time.
- **It is widely used in production.** PostgreSQL is a mature, open-source, ACID-compliant RDBMS used for operational and analytical workloads across finance, telecommunications, e-commerce and SaaS. It is also supported by every major cloud provider as a managed service (e.g. Amazon RDS, Google Cloud SQL, Azure Database for PostgreSQL), so a design built on it can move to the cloud without change.

### 1.3 Technical questions

1. How can a machine learning model be integrated with a database so that training data is pulled directly from the database and model outputs are persisted back into it?
2. How accurately can churn be predicted from the data stored in the database, and which algorithm performs best?
3. Does storing the data as normalized relational tables or as JSON documents affect data processing time or model performance?

### 1.4 Theoretical background

**Relational model and normalization.** In the relational model [6], data is stored in relations (tables) whose rows are identified by keys. Normalization removes redundancy by making every non-key attribute depend only on the key. In Third Normal Form (3NF), no non-key attribute depends on another non-key attribute. Views provide a stable, query-defined interface over the physical tables.

**Document model.** Document databases store each entity as a self-contained, possibly nested JSON document [14]. This favours flexible schemas and reading a whole entity at once, but values must be parsed from the document at query time. PostgreSQL's `JSONB` stores documents in a decomposed binary format that supports indexing (GIN) and field extraction with operators such as `->` and `->>` [2].

**Classification algorithms.**
- *Logistic Regression* models the log-odds of the positive class as a linear function of the features [10]. It is fast and interpretable, and is a strong baseline.
- *Random Forest* [4] is an ensemble of decision trees, each trained on a bootstrap sample with a random subset of features at every split. Averaging their votes reduces variance and captures non-linear interactions, such as contract type combined with tenure.
- *k-Nearest Neighbours* [11] classifies a point by the majority label of its *k* closest training points. It relies on distances, so feature scaling is essential.

**Evaluation metrics.** With TP, FP, TN and FN from the confusion matrix: accuracy = (TP+TN)/N; precision = TP/(TP+FP); recall = TP/(TP+FN); F1 = 2·precision·recall/(precision+recall); error rate = 1 − accuracy. Because only 26.5% of customers churn, accuracy alone is misleading: a model that always predicts "stay" would reach 73.5%. F1 and recall are therefore the main selection criteria. ROC AUC measures ranking quality independently of the decision threshold.

---

## 2. System Architecture

![System architecture](architecture.png)

*Figure 1 — System architecture (source file: `docs/architecture.svg`).*

### 2.1 Components

| Component | Technology | Responsibility |
|---|---|---|
| Database | PostgreSQL 16 (container `db`) | Stores source data, JSONB copy, model runs, predictions, benchmark results; exposes views |
| Data loader | `load_data.py` (pandas, SQLAlchemy) | One-time import of the Kaggle CSV in a single transaction |
| Feature retrieval & preprocessing | `features.py` | SQL query on `v_customer_features`; cleaning, feature engineering, encoding, scaling |
| Training | `train.py` (scikit-learn 1.9) | Train/test split, trains 3 models, computes metrics, stores runs, activates the best |
| Scoring / write-back | `scoring.py` | Loads active model, computes probability and risk level, UPSERTs into `predictions` |
| Model store | Docker volume `models` (joblib) | Persists fitted pipelines; the path is stored in `model_runs.model_path` |
| API & dashboard | FastAPI + Uvicorn + Jinja2 | REST endpoints and HTML dashboard that read only from the database |
| Benchmark | `benchmark.py` | Times relational vs JSONB retrieval; stores results in `benchmark_results` |
| Client | Web browser, curl, Swagger UI | Views results and submits new customers |

No cache layer is used. The full dataset is small (about 3 MB), the feature query runs in tens of milliseconds, and PostgreSQL's shared buffers already keep the working set in memory.

### 2.2 Data flow

1. **Import (once).** The CSV is read with pandas and inserted into `customers`, `services`, `billing` and `customers_doc` in one transaction.
2. **① Retrieval.** `train.py` runs `SELECT … FROM v_customer_features WHERE churned IS NOT NULL`. The view joins the three source tables, and the result goes straight into a pandas DataFrame through SQLAlchemy and psycopg 3.
3. **Preprocessing and training** happen in memory in the app container.
4. **② Metrics write-back.** One row per algorithm is inserted into `model_runs` (metrics, hyper-parameters, confusion matrix, timings, model file path). The best F1 is flagged `is_active`.
5. **③ Prediction write-back.** All 7,043 customers are scored by the active model, and the results are UPSERTed into `predictions` along with the split each row belonged to (train/test).
6. **Serving.** The dashboard and `/api/*` endpoints read `v_active_predictions` and `model_runs`.
7. **Online loop.** `POST /api/customers` inserts a new, unlabelled customer into the source tables, reads them back through the same view, scores them and stores the prediction with `data_split = 'new'`.

### 2.3 Protocols and deployment

- Client ⇄ API: **HTTP/1.1** with JSON (REST) and HTML (dashboard).
- API/ML code ⇄ database: **PostgreSQL wire protocol over TCP port 5432**, using psycopg 3 through SQLAlchemy 2 with a connection pool.
- Deployment: **single machine**. Two containers run under Docker Compose on one bridge network, and the app reaches the database by its service name `db`. The system is not distributed. Section 6 discusses how it could be scaled out.

---

## 3. Database Design

![ER diagram](er_diagram.png)

*Figure 2 — Entity-relationship diagram (source file: `docs/er_diagram.mmd`).*

### 3.1 Source data tables (relational, 3NF)

The original CSV is a single wide table with 21 columns. It was decomposed by concern into three tables that share the primary key `customer_id` in a **1:1 relationship**:

| Table | Key fields and types | Purpose |
|---|---|---|
| `customers` | `customer_id VARCHAR(20) PK`, `gender VARCHAR CHECK`, `senior_citizen/partner/dependents BOOLEAN`, `tenure_months SMALLINT CHECK ≥ 0`, `churned BOOLEAN NULL`, `created_at TIMESTAMPTZ` | Demographics and the ground-truth label |
| `services` | `customer_id PK/FK`, `phone_service BOOLEAN`, `internet_service VARCHAR CHECK IN ('DSL','Fiber optic','No')`, 7 add-on service columns `VARCHAR` | Subscribed services |
| `billing` | `customer_id PK/FK`, `contract_type VARCHAR CHECK`, `paperless_billing BOOLEAN`, `payment_method VARCHAR`, `monthly_charges NUMERIC(8,2)`, `total_charges NUMERIC(10,2) NULL` | Contract and payment |

**Normalization approach.** Every non-key attribute depends only on `customer_id`, and there are no transitive dependencies, so each table is in 3NF. The split is a vertical partition by meaning. It does not remove redundancy (the original data has none across rows), but it gives three benefits: each area can change independently (for example, adding service columns), queries touch narrower tables, and constraints are grouped logically. Low-cardinality categorical values are kept as constrained `VARCHAR`s rather than separate lookup tables, because they are few, stable, and are one-hot encoded by the model anyway.

**Design decisions.**
- *Booleans* replace the "Yes/No" strings for true binary attributes. Three-valued fields such as `online_security` ('Yes' / 'No' / 'No internet service') stay as text because the third value carries meaning.
- *`total_charges` is nullable.* In the raw data, 11 customers with zero tenure have a blank value. Storing it as `NULL` instead of 0 keeps the meaning honest, and the preprocessing step decides how to fill it.
- *`churned` is nullable* so that new customers can be stored before their outcome is known.
- `ON DELETE CASCADE` on child tables keeps the 1:1 rows consistent.

### 3.2 Document table (for comparison)

`customers_doc(customer_id PK, doc JSONB)` stores the same customer as one nested document, the way it would be modelled in MongoDB:

```json
{
  "demographics": {"gender": "Female", "senior_citizen": false, "partner": true, "dependents": false},
  "tenure_months": 1,
  "services": {"phone_service": false, "internet_service": "DSL", "online_security": "No", "...": "..."},
  "billing": {"contract_type": "Month-to-month", "payment_method": "Electronic check",
              "monthly_charges": 29.85, "total_charges": 29.85, "paperless_billing": true},
  "churned": false
}
```

A GIN index (`jsonb_path_ops`) supports containment queries such as `doc @> '{"billing":{"contract_type":"Two year"}}'`.

### 3.3 Model output tables

| Table | Key fields | Purpose |
|---|---|---|
| `model_runs` | `run_id SERIAL PK`, `algorithm`, `params JSONB`, `accuracy`, `precision_score`, `recall`, `f1_score`, `roc_auc`, `error_rate NUMERIC(6,4)`, `confusion JSONB`, `query_seconds`, `train_seconds`, `model_path`, `is_active BOOLEAN` | Model registry and experiment log |
| `predictions` | `prediction_id BIGSERIAL PK`, `run_id FK`, `customer_id FK`, `churn_probability NUMERIC(5,4) CHECK 0–1`, `predicted_churn BOOLEAN`, `risk_level CHECK IN ('low','medium','high')`, `data_split CHECK IN ('train','test','new')`, `predicted_at` | Model outputs per customer and run (1:N from both customers and model_runs) |
| `benchmark_results` | `storage_model`, `median_ms`, `p95_ms`, `storage_bytes` | Stored benchmark evidence |

`params` and `confusion` are stored as JSONB because their structure varies by algorithm. This is a deliberate hybrid: relational columns for values that are queried and compared, and documents for metadata that is only displayed.

### 3.4 Indexes and views

| Index / view | Reason |
|---|---|
| Primary keys (B-tree) on all tables | Joins on `customer_id`; single-customer lookups by the API |
| `idx_customers_churned` | Filter labelled vs unlabelled rows for training |
| `idx_billing_contract` | Frequent grouping/filtering by contract type in analysis |
| `UNIQUE (run_id, customer_id)` on `predictions` | One prediction per customer per run; enables `INSERT … ON CONFLICT` upsert |
| `idx_predictions_run_risk (run_id, risk_level, churn_probability DESC)` | Dashboard query "top-risk customers of the active run" |
| Partial unique index `uq_model_runs_active ON (is_active) WHERE is_active` | Database-level guarantee that at most one model is active |
| GIN on `customers_doc.doc` | Containment queries on documents |
| View `v_customer_features` | The single, versionable definition of the model's input |
| View `v_active_predictions` | Predictions of the active model joined with customer context |

---

## 4. Machine Learning Pipeline

### 4.1 Data retrieval (SQL)

```sql
SELECT customer_id, gender, senior_citizen, partner, dependents, tenure_months,
       phone_service, multiple_lines, internet_service, online_security, online_backup,
       device_protection, tech_support, streaming_tv, streaming_movies,
       contract_type, paperless_billing, payment_method, monthly_charges, total_charges,
       churned
FROM v_customer_features
WHERE churned IS NOT NULL
ORDER BY customer_id;
```

This query returns 7,043 rows in about 50 ms, including the conversion to a DataFrame. `ORDER BY` makes the train/test split reproducible.

### 4.2 Preprocessing

1. **Type cleaning:** `NUMERIC` values are converted to floats, and booleans to 0/1.
2. **Missing values:** a `NULL` `total_charges` for a customer with tenure 0 is set to 0 (nothing has been billed yet). Any other remaining numeric gaps are filled with the training-set median.
3. **Feature engineering:** `avg_monthly_spend = total_charges / tenure_months` captures price changes over the customer's life.
4. **Normalization:** z-score scaling (`StandardScaler`) of the four numeric features. This is required for kNN and Logistic Regression.
5. **Encoding:** one-hot encoding of the 11 categorical features (`handle_unknown='ignore'` keeps the model safe if a new category appears).
6. **Split:** stratified 80/20 train/test split (5,634 / 1,409 rows, `random_state = 42`). The churn rate is 26.5% in both parts.

All transformations live inside a scikit-learn `Pipeline` together with the classifier. This means the exact same preprocessing is applied at training time, in batch scoring and in the API, and the scaler and encoder are fitted only on training data (no leakage).

### 4.3 Algorithms

| Algorithm | Main settings | Why |
|---|---|---|
| Logistic Regression | `class_weight='balanced'`, `max_iter=2000` | Interpretable linear baseline |
| Random Forest | 300 trees, `max_depth=10`, `min_samples_leaf=5`, `class_weight='balanced'` | Non-linear interactions, robust to mixed feature types |
| kNN | `k=25`, distance-weighted | Instance-based comparison point |

`class_weight='balanced'` compensates for the 26.5% / 73.5% class imbalance and pushes the models towards higher recall. Missing a churner costs more than contacting a loyal customer.

### 4.4 Results

All values come from the `model_runs` table (test set, n = 1,409, threshold 0.5).

| Model | Accuracy | Precision | Recall | F1 | ROC AUC | Error rate | Train time |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.7395 | 0.5060 | **0.7861** | 0.6157 | 0.8433 | 0.2605 | 0.06 s |
| **Random Forest** ★ | 0.7630 | 0.5373 | 0.7701 | **0.6330** | **0.8467** | 0.2370 | 0.97 s |
| kNN | **0.7899** | **0.6147** | 0.5588 | 0.5854 | 0.8184 | **0.2101** | 0.03 s |

Confusion matrix of the deployed Random Forest:

| | Predicted stay | Predicted churn |
|---|---|---|
| **Actual stay** | 787 (TN) | 248 (FP) |
| **Actual churn** | 86 (FN) | 288 (TP) |

**Interpretation.** kNN has the highest accuracy, but only because it predicts the majority class more often: it misses 44% of churners (recall 0.559). Random Forest finds 77% of churners while keeping precision above 0.53, so it has the best F1 and AUC and was activated. Logistic Regression is a close second, which shows that most of the signal is close to linear.

The most important Random Forest features were contract type = month-to-month (0.152), tenure (0.131), total charges (0.098), average monthly spend and monthly charges (0.058 each), two-year contract (0.057), no tech support (0.056) and no online security (0.049). Short-tenure, month-to-month customers without support services are the most likely to leave.

### 4.5 Outputs shown back in the system

The predictions table lets the business act on the results directly with SQL:

| Risk level | Customers | Mean predicted probability | Actual churn rate |
|---|---|---|---|
| High (p ≥ 0.7) | 1,570 | 0.815 | 73.3% |
| Medium (0.4 ≤ p < 0.7) | 1,685 | 0.554 | 34.7% |
| Low (p < 0.4) | 3,790 | 0.155 | 3.5% |

The dashboard (Figure 3) shows the active model's metrics, the confusion matrix, the risk distribution, predicted vs actual churn by contract type, the highest-risk customers, all training runs and the benchmark results, all queried live from PostgreSQL. A form inserts a new customer and shows the stored prediction immediately. For example, a 2-month, month-to-month fibre customer paying $90 was scored at 0.875 (high), while a 60-month, two-year DSL customer with tech support was scored at 0.130 (low).

![Dashboard](dashboard.png)

*Figure 3 — Dashboard served by FastAPI from the database.*

### 4.6 Effect of the data structure (relational vs JSON document)

`benchmark.py` retrieved the complete 7,043-row feature matrix 30 times per method, after a warm-up and `VACUUM ANALYZE`:

| Storage model / access pattern | Median | p95 | Storage (data + indexes) |
|---|---|---|---|
| Relational: 3-table JOIN view | **43.1 ms** | 55.1 ms | **2.9 MB** (1.8 MB data + 1.1 MB idx) |
| JSONB: fields extracted in SQL (`doc->'billing'->>'…'`) | 48.8 ms | 66.3 ms | 8.5 MB (4.6 MB data + 3.9 MB idx) |
| JSONB: whole documents, flattened in Python | 184.3 ms | 258.2 ms | 8.5 MB |

Training the same Random Forest on data from the relational view and from the JSONB documents gave **identical F1 = 0.6330**.

**Discussion.**
- **Model performance does not depend on the storage model.** Once the data is a feature matrix, the algorithm sees the same numbers either way.
- **Processing time and space do.** The relational version is the fastest even with a three-way join, because columns are already typed and fixed-width values are stored compactly. With JSONB, every key name is stored in every document, and each value has to be extracted and cast at query time.
- **Where the transformation happens matters most.** Pulling raw documents and flattening them in the client (the typical pattern with a document store such as MongoDB) was about **4× slower** than doing it in SQL. This is because the whole JSON text is transferred and parsed in Python.
- The document model would be the better choice if customer attributes differed a lot between customers, or changed often (for example, a variable list of products). For this dataset, with a fixed schema, the relational model is both simpler for ML and more efficient.

---

## 5. Implementation and Setup

### 5.1 Software and versions

| Software | Version |
|---|---|
| PostgreSQL | 16 (Docker image `postgres:16-alpine`; tested on 16.15) |
| Python | 3.13 (Docker image `python:3.13-slim`) |
| scikit-learn | 1.9.1 |
| pandas / NumPy | 3.0.5 / 2.5.3 |
| SQLAlchemy / psycopg | 2.1.9 / 3.3.9 |
| FastAPI / Uvicorn / Jinja2 | 0.165.0 / 0.54.0 / 3.1.6 |
| joblib | 1.6.0 |
| Docker Engine / Compose | 24+ / v2 |

### 5.2 Running with Docker (recommended)

```bash
git clone [GitHub URL] churn-db-ml
cd churn-db-ml
docker compose up --build
```

`docker-compose.yml` defines two services:

- **db**: `postgres:16-alpine` with user/password/db `churn`/`churn`/`churn_db`, port 5432 and a named volume `pgdata`. `./db/init` is mounted at `/docker-entrypoint-initdb.d`, so the schema is created automatically on first start. A `pg_isready` health check makes the app wait until the database is ready.
- **app**: built from the `Dockerfile` (`python:3.13-slim` + `requirements.txt`), with `DATABASE_URL=postgresql+psycopg://churn:churn@db:5432/churn_db` and port 8000. A named volume `models` keeps model files across restarts.

On start-up the app container runs `scripts/entrypoint.sh`:

```sh
python -m app.load_data --if-empty      # CSV -> PostgreSQL (first run only)
python -m app.train --if-no-model       # SQL -> model -> model_runs + predictions
python -m app.benchmark --if-empty      # relational vs JSONB benchmark
uvicorn app.api:app --host 0.0.0.0 --port 8000
```

Then open `http://localhost:8000` for the dashboard and `http://localhost:8000/docs` for the interactive API documentation.

Other commands:

```bash
docker compose exec app python -m app.train        # retrain, creates new model_runs rows
docker compose exec db psql -U churn -d churn_db   # SQL shell
docker compose down -v                             # remove containers and data
```

### 5.3 Running locally without Docker

```bash
psql -U postgres -c "CREATE USER churn WITH PASSWORD 'churn';"
psql -U postgres -c "CREATE DATABASE churn_db OWNER churn;"
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export DATABASE_URL=postgresql+psycopg://churn:churn@localhost:5432/churn_db
python -m app.load_data && python -m app.train && python -m app.benchmark
uvicorn app.api:app --port 8000
```

### 5.4 Configuration

| Setting | Default | Where |
|---|---|---|
| `DATABASE_URL` | `postgresql+psycopg://churn:churn@localhost:5432/churn_db` | env var, `app/db.py` |
| `MODEL_DIR` | `./models` (`/app/models` in Docker) | env var |
| Decision threshold | 0.5 | `app/scoring.py` (`THRESHOLD`) |
| Risk levels | high ≥ 0.7, medium ≥ 0.4 | `app/scoring.py` (`risk_level`) |
| Test size / seed | 0.2 / 42 | `app/train.py` |

### 5.5 Example API call

```bash
curl -X POST http://localhost:8000/api/customers -H "Content-Type: application/json" \
  -d '{"customer_id":"NEW-0001","tenure_months":2,"contract_type":"Month-to-month",
       "internet_service":"Fiber optic","monthly_charges":90}'
```

```json
{"customer_id":"NEW-0001","churn_probability":0.8746,"predicted_churn":true,
 "risk_level":"high","data_split":"new","run_id":2,"algorithm":"RandomForest"}
```

---

## 6. Conclusion and Evaluation

### 6.1 Summary

The project shows a complete, two-way integration between PostgreSQL and a machine learning model. Data is imported once and never read from a file again. The model's input is defined as a SQL view, its training history and metrics are stored in a model registry table, and its predictions are written back as ordinary rows that any SQL client, dashboard or application can use. The deployed Random Forest reaches F1 0.633, recall 0.770 and ROC AUC 0.847. Its risk levels separate customers clearly (73.3% vs 3.5% actual churn in the high and low groups). The storage comparison showed that the data structure affects retrieval time and storage size (relational was fastest and about 3× smaller), but not model quality.

### 6.2 Strengths

- **True database integration:** both reading and writing go through SQL, inside transactions and with integrity constraints.
- **Reproducibility and traceability:** every run is stored with its parameters, metrics and model file. Each prediction references the run that produced it, so results can be audited and compared over time.
- **One-command deployment** with Docker Compose. The schema, data, model and dashboard are created automatically.
- **Same preprocessing everywhere** thanks to the scikit-learn pipeline, which avoids training/serving skew.
- **Real-time scoring** of new customers through the API.

### 6.3 Weaknesses

- Precision is moderate (0.54): about half of the customers flagged as churners would actually stay, which raises the cost of retention campaigns.
- The dataset is a static snapshot with no time dimension, so the model cannot use behavioural trends such as declining usage.
- Hyper-parameters were set manually rather than tuned with cross-validation.
- Training loads the full dataset into memory, which is fine for 7,043 rows but not for hundreds of millions.
- The API has no authentication, and the database credentials are defaults intended for local use only.

### 6.4 Suggestions for improvement

- Tune hyper-parameters with `GridSearchCV` or `RandomizedSearchCV`, and try gradient-boosting models (XGBoost, LightGBM).
- Choose the decision threshold from the business cost of false positives vs false negatives, instead of using 0.5.
- Schedule retraining (cron or Airflow), and monitor data drift by comparing the feature distributions of new rows with the training set, both of which can be computed in SQL.
- Add explanations per prediction (SHAP values) and store them in a JSONB column.
- Evaluate in-database ML (e.g. PostgresML or Apache MADlib) to train and predict without moving data out of PostgreSQL.
- Add authentication, secrets management and HTTPS before any real deployment.

### 6.5 Scalability and real-world suitability

The architecture is suitable for a small or medium business as it stands. For larger scale:

- **Reads:** dashboard and API traffic can be served from PostgreSQL streaming read replicas, and several stateless API containers can run behind a load balancer.
- **Data volume:** `predictions` can be partitioned by `run_id` or date (declarative partitioning). Training can read in batches (server-side cursors) or from a sample. For very large data, the feature view can be materialized and refreshed periodically.
- **Writes:** batch scoring already uses set-based UPSERTs. For millions of rows, `COPY` into a staging table followed by a merge would be faster.
- **Distribution:** the stateless app layer scales horizontally without change. The database could scale out with Citus or a managed cloud PostgreSQL, and the model files could move from a Docker volume to object storage (S3) with an ML model registry (e.g. MLflow).

The design pattern itself is how churn models are typically used in industry: predictions stored as data next to the customer records, a registry of model versions, and an online scoring endpoint.

---

## References

[1] PostgreSQL Global Development Group, "PostgreSQL 16 Documentation." [Online]. Available: https://www.postgresql.org/docs/16/

[2] PostgreSQL Global Development Group, "JSON Types," *PostgreSQL 16 Documentation*, ch. 8.14. [Online]. Available: https://www.postgresql.org/docs/16/datatype-json.html

[3] F. Pedregosa *et al.*, "Scikit-learn: Machine learning in Python," *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.

[4] L. Breiman, "Random forests," *Machine Learning*, vol. 45, no. 1, pp. 5–32, 2001.

[5] BlastChar (IBM sample data), "Telco Customer Churn," Kaggle, 2018. [Online]. Available: https://www.kaggle.com/datasets/blastchar/telco-customer-churn

[6] E. F. Codd, "A relational model of data for large shared data banks," *Communications of the ACM*, vol. 13, no. 6, pp. 377–387, 1970.

[7] S. Ramírez, "FastAPI Documentation." [Online]. Available: https://fastapi.tiangolo.com/

[8] SQLAlchemy Authors, "SQLAlchemy 2.x Documentation." [Online]. Available: https://docs.sqlalchemy.org/

[9] Docker Inc., "Docker Compose Documentation." [Online]. Available: https://docs.docker.com/compose/

[10] D. W. Hosmer, S. Lemeshow, and R. X. Sturdivant, *Applied Logistic Regression*, 3rd ed. Hoboken, NJ, USA: Wiley, 2013.

[11] T. Cover and P. Hart, "Nearest neighbor pattern classification," *IEEE Transactions on Information Theory*, vol. 13, no. 1, pp. 21–27, 1967.

[12] W. Verbeke, K. Dejaeger, D. Martens, J. Hur, and B. Baesens, "New insights into churn prediction in the telecommunication sector: A profit driven data mining approach," *European Journal of Operational Research*, vol. 218, no. 1, pp. 211–229, 2012.

[13] D. Varrazzo and the Psycopg Team, "Psycopg 3 Documentation." [Online]. Available: https://www.psycopg.org/psycopg3/docs/

[14] MongoDB Inc., "Data Modeling," *MongoDB Manual*. [Online]. Available: https://www.mongodb.com/docs/manual/data-modeling/
