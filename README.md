# Projet ML M2 CDSD — Détection de fraude & Segmentation client

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.36-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)](https://docs.docker.com/compose/)
[![CI](https://img.shields.io/badge/CI-GitHub_Actions-2088FF?logo=github-actions&logoColor=white)](.github/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Academic-blue)](#licence)

**Master 2 CDSD — ISM Dakar (2025-2026)**
Projet Data Science : ML supervisé, Clustering, MLOps complet.

📄 **[Rapport technique (21 pages)](docs/Rapport_Technique_ML_M2CDSD.docx)** · 🎞️ **[Slides de soutenance](docs/Slides_Soutenance_ML_M2CDSD.pptx)** · 🏗️ **[Architecture MLOps](docs/architecture_mlops.md)**

---

## Objectif global

Industrialiser deux cas d'usage pour une entreprise financière et marketing :

1. **Exercice 1** — Détection automatique de transactions frauduleuses (supervisé)
2. **Exercice 2** — Segmentation comportementale des clients (non supervisé)
3. **Partie commune** — Architecture MLOps (API REST, dashboard, Docker, CI/CD)

---

## Arborescence du projet

```
projet-ml-m2cdsd/
├── README.md                          # Ce fichier
├── requirements.txt                   # Dépendances Python
├── docker-compose.yml                 # Orchestration API + Dashboard
├── .gitignore
│
├── data/                              # Datasets
│   ├── README.md
│   ├── data_cluster.csv               # Exo 2 (inclus)
│   └── detection_fraude.csv           # Exo 1 (à placer, ~80 MB, exclu de Git)
│
├── notebooks/                         # Analyses Jupyter
│   ├── exercice1_detection_fraude.ipynb
│   └── exercice2_clustering.ipynb
│
├── models/                            # Modèles sérialisés
│   ├── fraud_detection_model.joblib
│   └── customer_segmentation_model.joblib
│
├── api/                               # API FastAPI
│   ├── main.py
│   ├── schemas.py
│   └── Dockerfile
│
├── dashboard/                         # Dashboard Streamlit
│   ├── app.py
│   └── Dockerfile
│
├── docs/                              # Documentation
│   ├── architecture_mlops.md
│   ├── Rapport_Technique_ML_M2CDSD.docx
│   └── Slides_Soutenance_ML_M2CDSD.pptx
│
├── tests/                             # Tests unitaires API
│   └── test_api.py
│
└── .github/workflows/                 # CI/CD GitHub Actions
    └── ci.yml
```

---

## Installation locale

### Prérequis
- Python **3.10+** (3.11 recommandé)
- pip
- (Optionnel) Docker + docker-compose pour l'orchestration

### Installation

```bash
# 1. Cloner et entrer dans le dossier
git clone https://github.com/<TON-USERNAME>/projet-ml-m2cdsd.git
cd projet-ml-m2cdsd

# 2. Créer un venv
python -m venv venv

# Activer (WSL / Linux / macOS)
source venv/bin/activate
# Activer (Windows PowerShell)
.\venv\Scripts\Activate.ps1

# 3. Installer les dépendances
pip install --upgrade pip
pip install -r requirements.txt

# 4. Placer les datasets dans data/
#    - detection_fraude.csv  (séparateur ;)
#    - data_cluster.csv      (séparateur ; — déjà inclus)
```

---

## Utilisation

### 1. Notebooks Jupyter

```bash
# Lancer Jupyter
jupyter notebook
```
Ouvrir successivement :
- `notebooks/exercice1_detection_fraude.ipynb`
- `notebooks/exercice2_clustering.ipynb`

⚠️ Lancer les notebooks **depuis le dossier `notebooks/`** (chemins relatifs `../data/`).

### 2. API FastAPI

```bash
cd api
uvicorn main:app --reload --port 8000
```
- API accessible sur **http://localhost:8000**
- **Documentation Swagger interactive** : http://localhost:8000/docs
- Health check : http://localhost:8000/health

**Exemple d'appel** :
```bash
curl -X POST http://localhost:8000/predict_fraud \
  -H "Content-Type: application/json" \
  -d '{
    "step": 1, "type": "CASH_OUT", "amount": 181000,
    "oldbalanceOrg": 181000, "newbalanceOrig": 0,
    "oldbalanceDest": 0, "newbalanceDest": 0
  }'
```

### 3. Dashboard Streamlit

```bash
cd dashboard
streamlit run app.py
```
- Dashboard accessible sur **http://localhost:8501**
- 3 onglets : Vue d'ensemble, Prédiction fraude, Segmentation client

### 4. Tests unitaires

```bash
# Depuis la racine du projet
pytest tests/ -v
```
**8 tests automatisés** sur l'API (validation des inputs + cohérence des prédictions).

### 5. Docker — tout lancer d'un coup

```bash
# Build + démarrage des 2 services
docker-compose up --build

# En arrière-plan
docker-compose up -d

# Logs en direct
docker-compose logs -f

# Arrêt
docker-compose down
```

Services :
- API : http://localhost:8000
- Dashboard : http://localhost:8501

---

## Résultats — Exercice 1 (détection de fraude)

| Indicateur | Valeur |
|---|---|
| Modèle retenu | **XGBoost** |
| AUPRC | **0.913** (meilleur des 5 modèles testés) |
| Recall au seuil tuné | **0.85** |
| Precision au seuil tuné | **0.87** |
| Seuil de production | **0.769** (F2-score max) |

**Modèles testés** : Régression Logistique, Random Forest, XGBoost, LightGBM (re-tuné), MLP.

---

## Résultats — Exercice 2 (segmentation)

| Indicateur | Valeur |
|---|---|
| Modèle retenu | **GMM (Gaussian Mixture Models)** — K=4 |
| Silhouette Score | **0.222** (meilleur des 4 algos) |
| Davies-Bouldin | 2.34 |
| Calinski-Harabasz | 291.2 |

**4 segments identifiés** :

| Segment | % clients | Stratégie marketing |
|---|---|---|
| Premium (haut revenu) | 4% | Fidélisation VIP, pas de remises |
| Famille active | 7% | Packs famille, offres saisonnières |
| Promo-sensibles | 54% | Soldes, codes promo, newsletters |
| Dormants | 35% | Win-back ciblé, enquêtes |

---

## Architecture MLOps

Voir le document complet : [`docs/architecture_mlops.md`](docs/architecture_mlops.md)

**Résumé** :
- Pipeline reproductible via notebooks (`random_state=42`)
- Modèles sérialisés en `.joblib` avec métadonnées
- Service via FastAPI (REST) + Streamlit (UI)
- Orchestration via docker-compose
- CI/CD via GitHub Actions (lint + tests + build)
- Monitoring proposé : Prometheus, KS test pour data drift

---

## Auteur

**EYEGHE BOULINGUI Joan** — M2 CDSD, ISM Dakar (2025-2026)

**Encadrant** : M. Momar Sall GUEYE — UE Machine Learning

**Soutenance** : 15 juin 2026

---

## Documents de soutenance

Les livrables documentaires sont disponibles dans le dossier [`docs/`](docs/) :

- 📄 **[Rapport technique](docs/Rapport_Technique_ML_M2CDSD.docx)** (21 pages, format Word) — analyse complète : données, méthodologie, modèles, MLOps, limites, perspectives.
- 🎞️ **[Slides de soutenance](docs/Slides_Soutenance_ML_M2CDSD.pptx)** (18 slides, format PowerPoint) — présentation orale.
- 🏗️ **[Architecture MLOps détaillée](docs/architecture_mlops.md)** (Markdown).

---

## Licence

Projet académique — M2 CDSD ISM Dakar (2025-2026).
