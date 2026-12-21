# One image runs all three services (API, MCP server, UI);
# docker-compose.yml decides which command each container runs.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

# 1. Dependencies first, so Docker can reuse this layer when only code changes.
#    The CPU-only build of PyTorch is much smaller than the default GPU build.
COPY requirements.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0 \
 && pip install -r requirements.txt

# 2. Application code and data
COPY app ./app
COPY scripts ./scripts
COPY data/policies ./data/policies
COPY ui ./ui
COPY .streamlit ./.streamlit

# 3. Download the embedding model and build the policy index at build time,
#    so containers start fast and need no download at runtime.
RUN python -m app.rag

# 4. Run as a normal user, not root
RUN useradd --create-home appuser && mkdir -p /app/db && chown -R appuser /app
USER appuser

EXPOSE 8000 8001 8501
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]