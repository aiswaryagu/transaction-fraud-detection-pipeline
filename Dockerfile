FROM python:3.13-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1

# xgboost requires the OpenMP runtime library, which isn't included in
# the slim base image by default.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY api/ api/
COPY models/best_model.joblib models/best_model.joblib
COPY models/metrics_summary.json models/metrics_summary.json
COPY models/cost_analysis_summary.json models/cost_analysis_summary.json

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]