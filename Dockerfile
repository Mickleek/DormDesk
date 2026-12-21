FROM python:3.13-slim
WORKDIR /srv/dormdesk
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONUTF8=1 \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MODEL_VARIANT=candidate
COPY requirements-model.txt requirements-api.txt ./
RUN python -m pip install --no-cache-dir --disable-pip-version-check -r requirements-api.txt
COPY app/ app/
COPY pipeline/ pipeline/
COPY data/ data/
COPY eval/ eval/
ARG CODE_REVISION=source-archive
ENV CODE_REVISION=$CODE_REVISION
LABEL org.opencontainers.image.revision=$CODE_REVISION
RUN python -m pipeline all
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=4s --retries=5 CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=3)"]
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
