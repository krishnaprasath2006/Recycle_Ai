FROM node:22-bookworm-slim AS web
WORKDIR /web
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim-bookworm AS export
WORKDIR /build/backend
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 && rm -rf /var/lib/apt/lists/*
COPY backend/requirements*.txt ./
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 torchvision==0.23.0 && pip install --no-cache-dir -r requirements.txt
COPY backend/models/*.pt ./models/
COPY backend/tools/export.py ./tools/
RUN python tools/export.py

FROM python:3.12-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 WARMUP=1 PORT=8000
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/* && useradd --create-home recycle
COPY backend/requirements-base.txt backend/requirements-serve.txt ./backend/
RUN pip install --no-cache-dir -r backend/requirements-serve.txt
COPY --from=export /build/backend/models/*.onnx ./backend/models/
COPY backend/models/class_names.json ./backend/models/
COPY backend/app ./backend/app
COPY --from=web /web/dist ./frontend/dist
USER recycle
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:'+os.environ['PORT']+'/health',timeout=3)"
CMD ["sh","-c","exec python -m uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port \"$PORT\" --limit-concurrency 32"]
