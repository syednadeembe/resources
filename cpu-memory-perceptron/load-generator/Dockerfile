FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080 \
    MODEL_URL=http://model:8000

WORKDIR /app
COPY app.py index.html /app/

EXPOSE 8080
USER 10001:10001

CMD ["python", "/app/app.py"]
