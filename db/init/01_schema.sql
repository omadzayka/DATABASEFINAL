-- =====================================================================
-- Customer Churn Prediction — PostgreSQL schema
-- Relational model (3NF, one-to-one split by concern) + a JSONB
-- document table used only for the relational-vs-document comparison.
-- =====================================================================

-- ---------- 1. Source data (relational) ------------------------------

-- Who the customer is (demographics) + ground-truth label
CREATE TABLE IF NOT EXISTS customers (
    customer_id     VARCHAR(20)  PRIMARY KEY,
    gender          VARCHAR(10)  NOT NULL CHECK (gender IN ('Male', 'Female')),
    senior_citizen  BOOLEAN      NOT NULL,
    partner         BOOLEAN      NOT NULL,
    dependents      BOOLEAN      NOT NULL,
    tenure_months   SMALLINT     NOT NULL CHECK (tenure_months >= 0),
    churned         BOOLEAN,                      -- NULL for new / unlabeled customers
    created_at      TIMESTAMPTZ  NOT NULL DEFAULT now()
);

-- Which services the customer subscribes to (1:1 with customers)
CREATE TABLE IF NOT EXISTS services (
    customer_id        VARCHAR(20) PRIMARY KEY REFERENCES customers(customer_id) ON DELETE CASCADE,
    phone_service      BOOLEAN     NOT NULL,
    multiple_lines     VARCHAR(20) NOT NULL,   -- 'Yes' | 'No' | 'No phone service'
    internet_service   VARCHAR(20) NOT NULL CHECK (internet_service IN ('DSL', 'Fiber optic', 'No')),
    online_security    VARCHAR(20) NOT NULL,   -- 'Yes' | 'No' | 'No internet service'
    online_backup      VARCHAR(20) NOT NULL,
    device_protection  VARCHAR(20) NOT NULL,
    tech_support       VARCHAR(20) NOT NULL,
    streaming_tv       VARCHAR(20) NOT NULL,
    streaming_movies   VARCHAR(20) NOT NULL
);

-- How the customer pays (1:1 with customers)
CREATE TABLE IF NOT EXISTS billing (
    customer_id        VARCHAR(20)   PRIMARY KEY REFERENCES customers(customer_id) ON DELETE CASCADE,
    contract_type      VARCHAR(20)   NOT NULL CHECK (contract_type IN ('Month-to-month', 'One year', 'Two year')),
    paperless_billing  BOOLEAN       NOT NULL,
    payment_method     VARCHAR(40)   NOT NULL,
    monthly_charges    NUMERIC(8,2)  NOT NULL CHECK (monthly_charges >= 0),
    total_charges      NUMERIC(10,2)             -- NULL for brand-new customers (tenure 0)
);

CREATE INDEX IF NOT EXISTS idx_billing_contract ON billing (contract_type);
CREATE INDEX IF NOT EXISTS idx_customers_churned ON customers (churned);

-- ---------- 2. Same data as JSON documents (for comparison) ----------

CREATE TABLE IF NOT EXISTS customers_doc (
    customer_id  VARCHAR(20) PRIMARY KEY,
    doc          JSONB       NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_customers_doc_gin ON customers_doc USING GIN (doc jsonb_path_ops);

-- ---------- 3. Machine-learning output (written back by the model) ---

CREATE TABLE IF NOT EXISTS model_runs (
    run_id          SERIAL       PRIMARY KEY,
    algorithm       VARCHAR(50)  NOT NULL,
    params          JSONB        NOT NULL DEFAULT '{}'::jsonb,
    train_rows      INTEGER      NOT NULL,
    test_rows       INTEGER      NOT NULL,
    accuracy        NUMERIC(6,4) NOT NULL,
    precision_score NUMERIC(6,4) NOT NULL,
    recall          NUMERIC(6,4) NOT NULL,
    f1_score        NUMERIC(6,4) NOT NULL,
    roc_auc         NUMERIC(6,4) NOT NULL,
    error_rate      NUMERIC(6,4) NOT NULL,
    confusion       JSONB        NOT NULL,          -- {"tn":..,"fp":..,"fn":..,"tp":..}
    query_seconds   NUMERIC(8,4) NOT NULL,          -- time to pull training data from DB
    train_seconds   NUMERIC(8,4) NOT NULL,
    model_path      TEXT         NOT NULL,
    is_active       BOOLEAN      NOT NULL DEFAULT FALSE,
    created_at      TIMESTAMPTZ  NOT NULL DEFAULT now()
);
-- At most one active (deployed) model at a time
CREATE UNIQUE INDEX IF NOT EXISTS uq_model_runs_active ON model_runs (is_active) WHERE is_active;

CREATE TABLE IF NOT EXISTS predictions (
    prediction_id      BIGSERIAL    PRIMARY KEY,
    run_id             INTEGER      NOT NULL REFERENCES model_runs(run_id) ON DELETE CASCADE,
    customer_id        VARCHAR(20)  NOT NULL REFERENCES customers(customer_id) ON DELETE CASCADE,
    churn_probability  NUMERIC(5,4) NOT NULL CHECK (churn_probability BETWEEN 0 AND 1),
    predicted_churn    BOOLEAN      NOT NULL,
    risk_level         VARCHAR(10)  NOT NULL CHECK (risk_level IN ('low', 'medium', 'high')),
    data_split         VARCHAR(10)  NOT NULL CHECK (data_split IN ('train', 'test', 'new')),
    predicted_at       TIMESTAMPTZ  NOT NULL DEFAULT now(),
    UNIQUE (run_id, customer_id)
);
CREATE INDEX IF NOT EXISTS idx_predictions_customer ON predictions (customer_id);
CREATE INDEX IF NOT EXISTS idx_predictions_run_risk ON predictions (run_id, risk_level, churn_probability DESC);

CREATE TABLE IF NOT EXISTS benchmark_results (
    bench_id        SERIAL       PRIMARY KEY,
    storage_model   VARCHAR(30)  NOT NULL,   -- 'relational_join' | 'jsonb_extract' | 'jsonb_raw'
    rows_returned   INTEGER      NOT NULL,
    median_ms       NUMERIC(10,3) NOT NULL,
    p95_ms          NUMERIC(10,3) NOT NULL,
    storage_bytes   BIGINT       NOT NULL,
    repetitions     INTEGER      NOT NULL,
    created_at      TIMESTAMPTZ  NOT NULL DEFAULT now()
);

-- ---------- 4. Views ---------------------------------------------------

-- The exact feature set the model reads (one row per customer)
CREATE OR REPLACE VIEW v_customer_features AS
SELECT c.customer_id, c.gender, c.senior_citizen, c.partner, c.dependents, c.tenure_months,
       s.phone_service, s.multiple_lines, s.internet_service, s.online_security, s.online_backup,
       s.device_protection, s.tech_support, s.streaming_tv, s.streaming_movies,
       b.contract_type, b.paperless_billing, b.payment_method, b.monthly_charges, b.total_charges,
       c.churned
FROM customers c
JOIN services  s USING (customer_id)
JOIN billing   b USING (customer_id);

-- Predictions of the currently active model, joined with customer info
CREATE OR REPLACE VIEW v_active_predictions AS
SELECT p.customer_id, p.churn_probability, p.predicted_churn, p.risk_level, p.data_split,
       p.predicted_at, c.churned AS actual_churn, c.tenure_months,
       b.contract_type, b.monthly_charges, m.run_id, m.algorithm
FROM predictions p
JOIN model_runs m ON m.run_id = p.run_id AND m.is_active
JOIN customers  c ON c.customer_id = p.customer_id
JOIN billing    b ON b.customer_id = p.customer_id;
