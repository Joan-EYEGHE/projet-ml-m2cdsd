"""
API FastAPI — Détection de fraude et segmentation client.

Endpoints :
- GET  /             → infos générales
- GET  /health       → health check
- GET  /docs         → documentation Swagger interactive (auto)
- POST /predict_fraud    → prédire si une transaction est frauduleuse
- POST /predict_segment  → prédire le segment d'un client
"""
import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from schemas import (
    TransactionInput, FraudPrediction,
    CustomerInput, SegmentPrediction,
    HealthResponse,
)

API_VERSION = "1.0.0"
models = {"fraud": None, "segmentation": None}


def find_model(filename: str) -> Path | None:
    """Cherche un modèle dans plusieurs emplacements (Docker / local)."""
    candidates = [
        Path(os.environ.get("MODELS_DIR", "")) / filename,
        Path("../models") / filename,
        Path("models") / filename,
        Path("/app/models") / filename,
        Path(__file__).parent.parent / "models" / filename,
    ]
    for p in candidates:
        if p.is_file():
            return p
    return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Charge les modèles au démarrage et libère à l'arrêt."""
    fraud_path = find_model("fraud_detection_model.joblib")
    if fraud_path:
        models["fraud"] = joblib.load(fraud_path)
        print(f"[OK] Modèle fraude chargé : {fraud_path}")
    else:
        print("[WARN] Modèle fraude introuvable")

    seg_path = find_model("customer_segmentation_model.joblib")
    if seg_path:
        models["segmentation"] = joblib.load(seg_path)
        print(f"[OK] Modèle segmentation chargé : {seg_path}")
    else:
        print("[WARN] Modèle segmentation introuvable")

    yield
    models.clear()


app = FastAPI(
    title="API ML — Détection de fraude & Segmentation client",
    description=(
        "API REST exposant deux modèles : détection de fraude bancaire (XGBoost) "
        "et segmentation client (GMM). Projet M2 CDSD — ISM Dakar."
    ),
    version=API_VERSION,
    lifespan=lifespan,
)


@app.get("/")
def root():
    return {
        "message": "API ML — Détection de fraude & Segmentation client",
        "version": API_VERSION,
        "documentation": "/docs",
        "endpoints": {
            "health": "GET /health",
            "predict_fraud": "POST /predict_fraud",
            "predict_segment": "POST /predict_segment",
        },
    }


@app.get("/health", response_model=HealthResponse)
def health_check():
    return HealthResponse(
        status="ok",
        fraud_model_loaded=models["fraud"] is not None,
        segmentation_model_loaded=models["segmentation"] is not None,
        api_version=API_VERSION,
    )


# ----- Fraude -----
def _build_fraud_features(t: TransactionInput, feature_names: list) -> pd.DataFrame:
    row = {
        "step": t.step, "amount": t.amount,
        "oldbalanceOrg": t.oldbalanceOrg, "newbalanceOrig": t.newbalanceOrig,
        "oldbalanceDest": t.oldbalanceDest, "newbalanceDest": t.newbalanceDest,
        "diff_solde_origine": t.oldbalanceOrg - t.newbalanceOrig,
        "diff_solde_dest": t.newbalanceDest - t.oldbalanceDest,
        "solde_origine_vide": int(t.newbalanceOrig == 0),
        "dest_pas_recu": int(t.amount > 0 and t.newbalanceDest == t.oldbalanceDest),
        "type_CASH_IN":   int(t.type == "CASH_IN"),
        "type_CASH_OUT":  int(t.type == "CASH_OUT"),
        "type_DEBIT":     int(t.type == "DEBIT"),
        "type_PAYMENT":   int(t.type == "PAYMENT"),
        "type_TRANSFER":  int(t.type == "TRANSFER"),
    }
    return pd.DataFrame([{c: row.get(c, 0) for c in feature_names}])


@app.post("/predict_fraud", response_model=FraudPrediction)
def predict_fraud(transaction: TransactionInput):
    if models["fraud"] is None:
        raise HTTPException(503, "Modèle fraude non chargé sur le serveur")

    artefact = models["fraud"]
    # Compat : selon la version, la clé est "model" (anglais) ou "modele" (français)
    model = artefact.get("modele") or artefact.get("model")
    feature_names = artefact["feature_names"]
    threshold = artefact["threshold_optimise"]

    X = _build_fraud_features(transaction, feature_names)
    proba = float(model.predict_proba(X)[0, 1])
    is_fraud = proba >= threshold

    if proba < 0.1:
        risk = "LOW"
    elif proba < 0.5:
        risk = "MEDIUM"
    elif proba < 0.85:
        risk = "HIGH"
    else:
        risk = "CRITICAL"

    return FraudPrediction(
        is_fraud=bool(is_fraud),
        fraud_probability=round(proba, 4),
        threshold_used=round(threshold, 4),
        risk_level=risk,
    )


# ----- Segmentation -----
def _build_customer_features(c: CustomerInput, feature_names: list) -> pd.DataFrame:
    has_partner = int(c.marital_status in ("Together", "Married"))
    children = c.kidhome + c.teenhome
    edu_map = {"Basic": "Undergrad", "2n Cycle": "Undergrad",
               "Graduation": "Graduate", "Master": "Postgraduate", "PhD": "Postgraduate"}
    edu_group = edu_map[c.education]

    row = {
        "Income": c.income, "Recency": c.recency,
        "MntWines": c.mnt_wines, "MntFruits": c.mnt_fruits,
        "MntMeatProducts": c.mnt_meat, "MntFishProducts": c.mnt_fish,
        "MntSweetProducts": c.mnt_sweet, "MntGoldProds": c.mnt_gold,
        "NumDealsPurchases": c.num_deals_purchases,
        "NumWebPurchases": c.num_web_purchases,
        "NumCatalogPurchases": c.num_catalog_purchases,
        "NumStorePurchases": c.num_store_purchases,
        "NumWebVisitsMonth": c.num_web_visits_month,
        "AcceptedCmp3": c.accepted_cmp3, "AcceptedCmp4": c.accepted_cmp4,
        "AcceptedCmp5": c.accepted_cmp5, "AcceptedCmp1": c.accepted_cmp1,
        "AcceptedCmp2": c.accepted_cmp2, "Complain": c.complain,
        "Response": c.response,
        "Age": 2014 - c.year_birth,
        "Children": children,
        "Has_Children": int(children > 0),
        "Family_Size": children + has_partner + 1,
        "Total_Spent": (c.mnt_wines + c.mnt_fruits + c.mnt_meat
                       + c.mnt_fish + c.mnt_sweet + c.mnt_gold),
        "Total_Purchases": (c.num_deals_purchases + c.num_web_purchases
                           + c.num_catalog_purchases + c.num_store_purchases),
        "Total_AcceptedCmps": (c.accepted_cmp1 + c.accepted_cmp2 + c.accepted_cmp3
                              + c.accepted_cmp4 + c.accepted_cmp5 + c.response),
        "Customer_Days": c.dt_customer_days,
        "Has_Partner": has_partner,
        "Education_Group_Postgraduate": int(edu_group == "Postgraduate"),
        "Education_Group_Undergrad":    int(edu_group == "Undergrad"),
    }
    return pd.DataFrame([{col: row.get(col, 0) for col in feature_names}])


@app.post("/predict_segment", response_model=SegmentPrediction)
def predict_segment(customer: CustomerInput):
    if models["segmentation"] is None:
        raise HTTPException(503, "Modèle segmentation non chargé sur le serveur")

    artefact = models["segmentation"]
    model = artefact.get("modele") or artefact.get("model")
    scaler = artefact["scaler"]
    feature_names = artefact["feature_names"]
    cluster_to_segment = artefact["cluster_to_segment"]

    X = _build_customer_features(customer, feature_names)
    X_scaled = scaler.transform(X)

    cluster_id = int(model.predict(X_scaled)[0])
    probas = model.predict_proba(X_scaled)[0]

    probabilities = {
        str(cluster_to_segment.get(i, f"Cluster {i}")): round(float(p), 4)
        for i, p in enumerate(probas)
    }

    return SegmentPrediction(
        cluster_id=cluster_id,
        segment_name=cluster_to_segment.get(cluster_id, f"Cluster {cluster_id}"),
        probabilities=probabilities,
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
