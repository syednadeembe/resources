FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000

WORKDIR /app

# The build context is the project root so both the model code and external
# training CSV can be copied into the image.
COPY model/ /app/model/
COPY training-data/ /app/training-data/

# Train during the image build. The generated weights become part of this image.
RUN python /app/model/train.py \
    --data /app/training-data/training_data.csv \
    --output /app/model/model_weights.json

EXPOSE 8000

USER 10001:10001

CMD ["python", "/app/model/app.py"]
