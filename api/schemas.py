"""
Schémas Pydantic pour les requêtes et réponses de l'API.
Utilise Pydantic v2.
"""
from pydantic import BaseModel, Field
from typing import Literal


# ============================================================================
# DÉTECTION DE FRAUDE
# ============================================================================
class TransactionInput(BaseModel):
    """Données brutes d'une transaction pour prédire si elle est frauduleuse."""

    step: int = Field(..., ge=0, description="Unité temporelle (heure)")
    type: Literal["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"] = Field(
        ..., description="Type de transaction"
    )
    amount: float = Field(..., ge=0, description="Montant de la transaction")
    oldbalanceOrg: float = Field(..., ge=0, description="Solde émetteur avant")
    newbalanceOrig: float = Field(..., ge=0, description="Solde émetteur après")
    oldbalanceDest: float = Field(..., ge=0, description="Solde destinataire avant")
    newbalanceDest: float = Field(..., ge=0, description="Solde destinataire après")

    model_config = {
        "json_schema_extra": {
            "examples": [{
                "step": 1,
                "type": "TRANSFER",
                "amount": 181.0,
                "oldbalanceOrg": 181.0,
                "newbalanceOrig": 0.0,
                "oldbalanceDest": 0.0,
                "newbalanceDest": 0.0,
            }]
        }
    }


class FraudPrediction(BaseModel):
    """Réponse de l'endpoint /predict_fraud."""

    is_fraud: bool = Field(..., description="Décision finale (au seuil tuné)")
    fraud_probability: float = Field(..., ge=0, le=1, description="Probabilité de fraude")
    threshold_used: float = Field(..., description="Seuil de décision appliqué")
    risk_level: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"] = Field(
        ..., description="Niveau de risque interprétable"
    )


# ============================================================================
# SEGMENTATION CLIENT
# ============================================================================
class CustomerInput(BaseModel):
    """Données d'un client pour prédire son segment."""

    year_birth: int = Field(..., ge=1940, le=2010, description="Année de naissance")
    education: Literal["Basic", "2n Cycle", "Graduation", "Master", "PhD"] = Field(...)
    marital_status: Literal[
        "Single", "Together", "Married", "Divorced", "Widow"
    ] = Field(...)
    income: float = Field(..., ge=0, description="Revenu annuel en €")
    kidhome: int = Field(..., ge=0, le=5, description="Nombre d'enfants <13 ans")
    teenhome: int = Field(..., ge=0, le=5, description="Nombre d'adolescents")
    dt_customer_days: int = Field(
        ..., ge=0, description="Jours depuis l'inscription"
    )
    recency: int = Field(..., ge=0, le=99, description="Jours depuis dernier achat")
    mnt_wines: float = Field(..., ge=0)
    mnt_fruits: float = Field(..., ge=0)
    mnt_meat: float = Field(..., ge=0)
    mnt_fish: float = Field(..., ge=0)
    mnt_sweet: float = Field(..., ge=0)
    mnt_gold: float = Field(..., ge=0)
    num_deals_purchases: int = Field(..., ge=0)
    num_web_purchases: int = Field(..., ge=0)
    num_catalog_purchases: int = Field(..., ge=0)
    num_store_purchases: int = Field(..., ge=0)
    num_web_visits_month: int = Field(..., ge=0)
    accepted_cmp1: int = Field(0, ge=0, le=1)
    accepted_cmp2: int = Field(0, ge=0, le=1)
    accepted_cmp3: int = Field(0, ge=0, le=1)
    accepted_cmp4: int = Field(0, ge=0, le=1)
    accepted_cmp5: int = Field(0, ge=0, le=1)
    complain: int = Field(0, ge=0, le=1)
    response: int = Field(0, ge=0, le=1, description="Réponse dernière campagne")

    model_config = {
        "json_schema_extra": {
            "examples": [{
                "year_birth": 1970,
                "education": "Graduation",
                "marital_status": "Married",
                "income": 60000,
                "kidhome": 0,
                "teenhome": 1,
                "dt_customer_days": 500,
                "recency": 30,
                "mnt_wines": 400, "mnt_fruits": 50, "mnt_meat": 300,
                "mnt_fish": 100, "mnt_sweet": 50, "mnt_gold": 80,
                "num_deals_purchases": 2, "num_web_purchases": 5,
                "num_catalog_purchases": 4, "num_store_purchases": 6,
                "num_web_visits_month": 5,
                "accepted_cmp1": 0, "accepted_cmp2": 0, "accepted_cmp3": 0,
                "accepted_cmp4": 0, "accepted_cmp5": 0,
                "complain": 0, "response": 0,
            }]
        }
    }


class SegmentPrediction(BaseModel):
    """Réponse de l'endpoint /predict_segment."""

    cluster_id: int = Field(..., description="ID du cluster GMM")
    segment_name: str = Field(..., description="Nom métier du segment")
    probabilities: dict = Field(
        ..., description="Probabilité d'appartenance à chaque cluster"
    )


# ============================================================================
# COMMUN
# ============================================================================
class HealthResponse(BaseModel):
    """Réponse du health check."""

    status: Literal["ok"]
    fraud_model_loaded: bool
    segmentation_model_loaded: bool
    api_version: str
