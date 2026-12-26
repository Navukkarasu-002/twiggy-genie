FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FRONTEND_HOST=0.0.0.0 \
    FRONTEND_PORT=3000

WORKDIR /app
COPY index.html approve.html config.js serve.py ./

RUN adduser --disabled-password --gecos "" appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 3000

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
  CMD python -c "import os, urllib.request; port = os.getenv('PORT') or os.getenv('FRONTEND_PORT', '3000'); urllib.request.urlopen(f'http://127.0.0.1:{port}/', timeout=3)"

CMD ["python", "serve.py"]
