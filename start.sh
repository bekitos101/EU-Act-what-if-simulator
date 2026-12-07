#!/bin/sh
# Single-port start (Render, or any host that exposes one port): the API runs inside the
# container on localhost:8000, Streamlit serves the UI on the port the host gives ($PORT).
set -e
uvicorn app.api.main:app --host 127.0.0.1 --port 8000 &
exec streamlit run ui/streamlit_app.py \
    --server.address 0.0.0.0 --server.port "${PORT:-8501}" --server.headless true
