
FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1

WORKDIR /app/solution-guidance

COPY solution-guidance/requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY solution-guidance/ ./
COPY cs-train/ /app/cs-train/
COPY cs-production/ /app/cs-production/

EXPOSE 5000

CMD ["python", "app.py"]
