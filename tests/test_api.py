"""
Tests unitaires pour l'API FastAPI.
Exécution : pytest tests/ -v
"""
import sys
from pathlib import Path

# Ajouter le dossier api/ au PYTHONPATH
sys.path.insert(0, str(Path(__file__).parent.parent / "api"))

import pytest
from fastapi.testclient import TestClient
from main import app


@pytest.fixture(scope="module")
def client():
    """
    TestClient avec contexte lifespan (charge les modèles au démarrage).
    scope="module" : un seul chargement pour tous les tests du module.
    """
    with TestClient(app) as c:
        yield c


def test_root_endpoint(client):
    """L'endpoint racine retourne les infos générales."""
    r = client.get("/")
    assert r.status_code == 200
    data = r.json()
    assert data["version"] == "1.0.0"
    assert "endpoints" in data


def test_health_endpoint(client):
    """Le health check répond et indique l'état des modèles."""
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert data["fraud_model_loaded"] is True
    assert data["segmentation_model_loaded"] is True


def test_predict_fraud_suspicious_transaction(client):
    """Transaction CASH_OUT qui vide le compte → détectée comme fraude."""
    r = client.post("/predict_fraud", json={
        "step": 1, "type": "CASH_OUT", "amount": 181000,
        "oldbalanceOrg": 181000, "newbalanceOrig": 0,
        "oldbalanceDest": 0, "newbalanceDest": 0,
    })
    assert r.status_code == 200
    data = r.json()
    assert data["is_fraud"] is True
    assert data["fraud_probability"] > 0.5
    assert data["risk_level"] in ["HIGH", "CRITICAL"]


def test_predict_fraud_normal_payment(client):
    """Petit paiement normal → non-fraude."""
    r = client.post("/predict_fraud", json={
        "step": 1, "type": "PAYMENT", "amount": 50,
        "oldbalanceOrg": 5000, "newbalanceOrig": 4950,
        "oldbalanceDest": 1000, "newbalanceDest": 1050,
    })
    assert r.status_code == 200
    data = r.json()
    assert data["is_fraud"] is False
    assert data["fraud_probability"] < 0.5


def test_predict_fraud_invalid_type(client):
    """Type inconnu → 422."""
    r = client.post("/predict_fraud", json={
        "step": 1, "type": "INVALID_TYPE", "amount": 100,
        "oldbalanceOrg": 100, "newbalanceOrig": 0,
        "oldbalanceDest": 0, "newbalanceDest": 0,
    })
    assert r.status_code == 422


def test_predict_fraud_negative_amount(client):
    """Montant négatif → 422."""
    r = client.post("/predict_fraud", json={
        "step": 1, "type": "PAYMENT", "amount": -100,
        "oldbalanceOrg": 100, "newbalanceOrig": 200,
        "oldbalanceDest": 0, "newbalanceDest": 0,
    })
    assert r.status_code == 422


def test_predict_segment_premium_customer(client):
    """Client haut revenu → segment identifiable."""
    r = client.post("/predict_segment", json={
        "year_birth": 1965, "education": "PhD", "marital_status": "Married",
        "income": 85000, "kidhome": 0, "teenhome": 0,
        "dt_customer_days": 800, "recency": 15,
        "mnt_wines": 800, "mnt_fruits": 100, "mnt_meat": 600,
        "mnt_fish": 200, "mnt_sweet": 80, "mnt_gold": 150,
        "num_deals_purchases": 1, "num_web_purchases": 6,
        "num_catalog_purchases": 8, "num_store_purchases": 10,
        "num_web_visits_month": 3,
        "accepted_cmp1": 1, "accepted_cmp2": 0, "accepted_cmp3": 0,
        "accepted_cmp4": 1, "accepted_cmp5": 1, "complain": 0, "response": 1,
    })
    assert r.status_code == 200
    data = r.json()
    assert "cluster_id" in data
    assert "segment_name" in data
    assert "probabilities" in data
    assert sum(data["probabilities"].values()) == pytest.approx(1.0, abs=0.01)


def test_predict_segment_invalid_year(client):
    """Année de naissance hors plage → 422."""
    r = client.post("/predict_segment", json={
        "year_birth": 1850,
        "education": "Graduation", "marital_status": "Single",
        "income": 30000, "kidhome": 0, "teenhome": 0,
        "dt_customer_days": 100, "recency": 30,
        "mnt_wines": 10, "mnt_fruits": 5, "mnt_meat": 10,
        "mnt_fish": 5, "mnt_sweet": 5, "mnt_gold": 5,
        "num_deals_purchases": 0, "num_web_purchases": 1,
        "num_catalog_purchases": 0, "num_store_purchases": 1,
        "num_web_visits_month": 1,
        "accepted_cmp1": 0, "accepted_cmp2": 0, "accepted_cmp3": 0,
        "accepted_cmp4": 0, "accepted_cmp5": 0, "complain": 0, "response": 0,
    })
    assert r.status_code == 422
