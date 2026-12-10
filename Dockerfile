# Web app container for the OTT recommender (the same request handler that ran on AWS Lambda, served locally).
#
# Build:  docker build -t ott-recsys-webapp .
# Run:    docker run --rm -p 127.0.0.1:8000:8000 -v "$(pwd)/data:/app/data:ro" ott-recsys-webapp
# Open:   http://127.0.0.1:8000
#
# The image holds code only. The data (MovieLens sample, serving bundle, user records, TMDB cache and posters) is NOT
# in the image and NOT in git: it is produced by the project scripts (see README.md) and mounted read-only at run time.
# No keys, no cloud: the container makes no network calls. Training (TensorFlow, XGBoost, SBERT) is not in this image;
# it runs offline with requirements.txt.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OTT_WEBAPP_HOST=0.0.0.0

WORKDIR /app

# Only what the serving path imports: numpy (scoring), pandas + pyarrow (movie metadata). Versions as in requirements.lock.txt.
RUN pip install --no-cache-dir numpy==2.5.4 pandas==3.1.0 pyarrow==26.0.0

COPY src/ ./src/
COPY webapp/ ./webapp/

# Run as an unprivileged user.
RUN useradd --create-home --uid 10001 app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4)"

CMD ["python", "webapp/server.py", "--port", "8000"]
