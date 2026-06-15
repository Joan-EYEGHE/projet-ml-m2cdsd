# ============================================================================
# Dockerfile — API FastAPI de détection de fraude et segmentation
# ============================================================================
FROM python:3.11-slim

LABEL maintainer="Joan EYEGHE BOULINGUI <M2 CDSD>"
LABEL description="API REST exposant les modèles ML (XGBoost + GMM)"

# Éviter les questions interactives et limiter la taille des layers
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Dépendances système minimales pour scikit-learn / xgboost / lightgbm
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
        curl \
    && rm -rf /var/lib/apt/lists/*

# Installer les dépendances Python EN PREMIER pour profiter du cache Docker
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# Copier le code de l'API
COPY api/ /app/

# Les modèles seront montés en volume au runtime
# (ou copiés via COPY models/ /app/models/ pour image self-contained)
COPY models/ /app/models/

EXPOSE 8000

# Healthcheck (curl installé ci-dessus)
HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Lancer l'API en production via uvicorn
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
