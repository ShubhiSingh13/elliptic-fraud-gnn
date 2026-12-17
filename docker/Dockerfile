FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app/src

COPY docker/requirements.txt /app/docker/requirements.txt

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir \
       --index-url https://download.pytorch.org/whl/cpu \
       --extra-index-url https://pypi.org/simple \
       "torch==2.12.1+cpu" \
    && pip install --no-cache-dir -r /app/docker/requirements.txt

COPY pyproject.toml /app/
COPY src/ /app/src/
COPY app/ /app/app/
COPY artifacts/ /app/artifacts/
COPY data/processed/elliptic/ /app/data/processed/elliptic/

RUN pip install --no-cache-dir --no-deps .

EXPOSE 8501

CMD ["streamlit", "run", "app/main.py", "--server.address=0.0.0.0", "--server.port=8501"]
