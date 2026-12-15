#!/bin/sh
# Container start-up: import data (first run only), train (first run only),
# benchmark (first run only), then serve the API + dashboard.
set -e
python -m app.load_data --if-empty
python -m app.train --if-no-model
python -m app.benchmark --if-empty
exec uvicorn app.api:app --host 0.0.0.0 --port 8000
