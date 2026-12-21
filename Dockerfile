# NOTE: this image has not been built or run in the development environment. Verify before use.
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY . .
ENV PYTHONPATH=/app/src
EXPOSE 8000
CMD ["uvicorn", "neurograph.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
