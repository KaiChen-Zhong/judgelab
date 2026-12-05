FROM python:3.11-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs
COPY data ./data
COPY benchmarks ./benchmarks

RUN pip install --no-cache-dir -e .

EXPOSE 8081
CMD ["judgelab", "serve", "--host", "0.0.0.0", "--port", "8081"]
