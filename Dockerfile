FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py train.py generate_data.py ./
COPY data ./data
COPY web ./web

EXPOSE 8000

# The model checkpoint is deliberately NOT copied into the image.
# Mount ./artifacts at runtime (see docker-compose.yml).
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
