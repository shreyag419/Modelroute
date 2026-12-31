FROM node:22-alpine AS frontend
WORKDIR /app
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ .
RUN npm run build

FROM python:3.13-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MODEL_DIR=/tmp/modelroute-models \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && useradd -u 10001 -M router
COPY src src
COPY reports reports
COPY backend backend
COPY --from=frontend /app/dist /app/static
USER router
EXPOSE 10000
CMD ["sh","-c","python -m backend.package --ensure && exec uvicorn backend.render:app --host 0.0.0.0 --port \"${PORT:-10000}\" --workers 1 --no-access-log --no-proxy-headers"]
