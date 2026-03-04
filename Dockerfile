FROM python:3.12-slim

WORKDIR /app

# System dependencies for OpenCV
RUN apt-get update && \
    apt-get install -y --no-install-recommends libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY server.py .

ENV DEEPX_MODEL_PATH=/models/model.dxnn
ENV DEEPX_HOST=0.0.0.0
ENV DEEPX_PORT=6000
ENV DEEPX_SCORE_THRESHOLD=0.5
ENV DEEPX_NMS_THRESHOLD=0.45
ENV DEEPX_LOG_LEVEL=INFO

EXPOSE 6000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:6000/')" || exit 1

ENTRYPOINT ["python", "server.py"]
