FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app/ae

COPY ae/requirements.txt /app/ae/requirements.txt
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r /app/ae/requirements.txt

COPY ae /app/ae

ENV PORT=10000

CMD ["sh", "-c", "gunicorn -w 1 -b 0.0.0.0:${PORT} ae3_2_3_sigmoid_pytorch:app"]