"""Database connection helpers (SQLAlchemy + psycopg 3)."""
import os
from pathlib import Path

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

DATABASE_URL = os.getenv(
    "DATABASE_URL", "postgresql+psycopg://churn:churn@localhost:5432/churn_db"
)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = Path(os.getenv("MODEL_DIR", PROJECT_ROOT / "models"))
SCHEMA_FILE = PROJECT_ROOT / "db" / "init" / "01_schema.sql"

_engine: Engine | None = None


def get_engine() -> Engine:
    global _engine
    if _engine is None:
        _engine = create_engine(DATABASE_URL, pool_pre_ping=True, future=True)
    return _engine


def ensure_schema() -> None:
    """Create tables/views if they don't exist (idempotent).

    In Docker the same file is executed automatically by the postgres image
    from /docker-entrypoint-initdb.d; this makes local runs work too.
    """
    sql = SCHEMA_FILE.read_text(encoding="utf-8")
    with get_engine().begin() as conn:
        conn.exec_driver_sql(sql)


def scalar(query: str, **params):
    with get_engine().connect() as conn:
        return conn.execute(text(query), params).scalar()
