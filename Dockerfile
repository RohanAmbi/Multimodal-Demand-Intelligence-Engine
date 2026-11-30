# Inference image for the XGBoost demand API.
# Training stays on the host. Only saved .pkl files are copied in.

FROM python:3.13-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY config.py .
COPY src ./src
COPY data/processed/demand_model/demand_preprocessor.pkl \
     data/processed/demand_model/demand_preprocessor.pkl
COPY data/processed/demand_model/demand_xgboost.pkl \
     data/processed/demand_model/demand_xgboost.pkl

EXPOSE 8000

CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
