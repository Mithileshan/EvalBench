FROM python:3.11-slim
WORKDIR /srv
COPY app app
COPY scripts scripts
COPY pyproject.toml .
RUN pip install --no-cache-dir ".[dashboard]"
COPY configs configs
COPY datasets datasets
COPY dashboard dashboard
CMD ["uvicorn","app.main:app","--host","0.0.0.0","--port","8000"]
