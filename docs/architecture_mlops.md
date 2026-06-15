# Architecture MLOps — Projet ML M2 CDSD

**Auteur** : Joan EYEGHE BOULINGUI — M2 CDSD ISM Dakar

Ce document décrit l'architecture industrielle des deux modèles ML du projet :
détection de fraude bancaire (XGBoost) et segmentation client (GMM).

---

## 1. Vue d'ensemble

```mermaid
flowchart LR
    A[Données brutes<br/>CSV] --> B[Pipeline<br/>Notebooks Jupyter]
    B --> C[Modèles entraînés<br/>.joblib]
    C --> D[API FastAPI<br/>REST]
    C --> E[Dashboard<br/>Streamlit]
    D --> F[Applications tierces]
    E --> G[Utilisateurs métier]
```

Le pipeline est volontairement **simple et lisible** : on charge des données,
on entraîne dans des notebooks reproductibles, on sérialise en `.joblib`, et on
sert via deux interfaces (API REST + dashboard).

---

## 2. Composants

### 2.1 Pipeline de données

```mermaid
flowchart TD
    A[CSV brut] --> B[Chargement pandas]
    B --> C[EDA & détection anomalies]
    C --> D[Nettoyage<br/>filtres + imputation]
    D --> E[Feature engineering]
    E --> F[Encodage One-Hot]
    F --> G[StandardScaler]
    G --> H[Modélisation]
    H --> I[Évaluation<br/>AUPRC, F2, Silhouette]
    I --> J[Sérialisation joblib]
```

**Reproductibilité** : `random_state=42` partout. Versions des bibliothèques
épinglées dans `requirements.txt`.

### 2.2 Modèles entraînés

| Modèle | Fichier | Algorithme | Métrique |
|---|---|---|---|
| Détection fraude | `fraud_detection_model.joblib` | XGBoost | AUPRC = 0.913 |
| Segmentation client | `customer_segmentation_model.joblib` | GMM K=4 | Silhouette = 0.222 |

Chaque artefact contient : modèle, scaler, features, seuil optimisé, métadonnées.

### 2.3 Service applicatif

```mermaid
flowchart LR
    U1[Application cliente] -->|HTTP POST| API[FastAPI<br/>port 8000]
    U2[Analyste métier] -->|Navigateur| DASH[Streamlit<br/>port 8501]
    API --> M1[fraud_model.joblib]
    API --> M2[segmentation_model.joblib]
    DASH --> M1
    DASH --> M2
```

- **API FastAPI** : intégrations système (autres apps, batch)
- **Dashboard Streamlit** : utilisateurs métier (marketing, conformité)
- Les deux services chargent les **mêmes fichiers** → cohérence garantie

### 2.4 Orchestration Docker

```mermaid
flowchart TB
    subgraph compose ["docker-compose"]
        API[Service api<br/>port 8000]
        DASH[Service dashboard<br/>port 8501]
        VOL[(Volume models/<br/>read-only)]
    end
    DASH -->|depends_on healthy| API
    API --> VOL
    DASH --> VOL
    EXT[Utilisateur] --> API
    EXT --> DASH
```

`docker-compose up` lance les deux services. Les modèles sont en volume
read-only → on peut mettre à jour un `.joblib` **sans rebuilder les images**.

---

## 3. Versioning

### 3.1 Code
- Git + GitHub, branches `main` / `develop` / `feature/*`
- Convention de commits : `type(scope): message`

### 3.2 Données
- CSV bruts **hors Git** (volumétrie + confidentialité)
- Évolution recommandée : **DVC** pour un versioning sérieux

### 3.3 Modèles
- Sauvegarde dans `models/` avec métadonnées
- Pour la prod : **MLflow Tracking Server** pour comparer et tracer les runs

---

## 4. Monitoring (proposition prod)

### 4.1 Performance technique

| Métrique | Cible | Outil |
|---|---|---|
| Latence p95 `/predict_fraud` | < 100 ms | Prometheus + Grafana |
| Disponibilité API | > 99.5 % | Healthcheck + UptimeRobot |

### 4.2 Performance modèle

| Type de dérive | Détection | Action |
|---|---|---|
| **Data drift** | Test KS sur features clés (Income, amount, type) | Alerte → ré-entraînement |
| **Concept drift** | Suivi du taux de fraude détecté en production | Ré-entraînement supervisé |
| **Stabilité clusters** | Recalcul Silhouette mensuel | Re-clustering si < 0.15 |

### 4.3 Logging
- Tous les appels API loggés (input + prédiction + latence)
- À durcir en prod : ElasticSearch ou Loki + Grafana

---

## 5. CI/CD

```mermaid
flowchart LR
    DEV[Développeur] -->|git push| GH[GitHub]
    GH -->|déclenche| CI[GitHub Actions]
    CI --> L[Install deps]
    L --> LINT[Lint ruff]
    LINT --> T[Tests pytest]
    T --> D[Build Docker]
    D -->|si main| REG[Registry]
    REG -->|déploiement| PROD[Production]
```

**Pipeline actuel** (`.github/workflows/ci.yml`) :
1. Installation des dépendances (cache pip)
2. Lint avec **ruff**
3. Tests automatisés avec **pytest** (8 tests API)
4. Build des images Docker (sur `main` uniquement)

**À ajouter en prod** :
- Push vers registry (Docker Hub, GHCR)
- Déploiement automatique (Kubernetes, ECS, Cloud Run)
- Tests de non-régression sur les performances modèle

---

## 6. Stratégie de ré-entraînement

```mermaid
flowchart TD
    A[Données fraîches mensuelles] --> B{Drift détecté?}
    B -->|Oui| C[Pipeline d'entraînement]
    B -->|Non| D[Monitoring continu]
    C --> E[Validation jeu de test]
    E --> F{Métriques OK?}
    F -->|Oui| G[Promotion en prod<br/>remplacement du .joblib]
    F -->|Non| H[Investigation]
    G --> D
    H --> C
```

**Fréquence recommandée** :
- Modèle fraude : **mensuel** (la fraude évolue vite)
- Modèle segmentation : **trimestriel** (profils clients stables)

---

## 7. Sécurité (à venir)

Points non implémentés (hors scope académique) mais à prévoir en prod :

- **Authentification API** : OAuth2 / API Keys via FastAPI Security
- **Rate limiting** : slowapi pour éviter les abus
- **HTTPS** : terminaison TLS via nginx ou Traefik
- **Secrets** : variables d'env, jamais en dur dans le code
- **Audit log** : qui appelle quoi quand

---

## Conclusion

Architecture **volontairement simple** pour un projet académique :
- Pas de Kubernetes, pas de Kafka, pas de feature store
- Tout tient sur une seule machine via Docker Compose
- Évolutive : chaque brique remplaçable indépendamment

C'est la bonne échelle pour un MVP. Une mise à l'échelle industrielle nécessiterait
les ajouts mentionnés dans les sections "à venir" et "à ajouter".
