"""
Dashboard Streamlit — Visualisation des modèles ML.

Trois onglets :
1. Vue d'ensemble : présentation du projet + métriques
2. Prédiction fraude : formulaire de transaction
3. Segmentation client : formulaire client

Le dashboard charge directement les modèles `.joblib` (autonome, pas besoin d'API).
"""
import os
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st


# ============================================================================
# Configuration de la page
# ============================================================================
st.set_page_config(
    page_title="ML Dashboard — M2 CDSD",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================================
# Chargement des modèles (caché pour performance)
# ============================================================================
def find_model(filename: str) -> Path | None:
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


@st.cache_resource
def load_models():
    """Charge les deux modèles une seule fois (cache Streamlit)."""
    fraud_path = find_model("fraud_detection_model.joblib")
    seg_path = find_model("customer_segmentation_model.joblib")

    fraud = joblib.load(fraud_path) if fraud_path else None
    seg = joblib.load(seg_path) if seg_path else None
    return fraud, seg, fraud_path, seg_path


fraud_artefact, seg_artefact, fraud_path, seg_path = load_models()


def get_model(artefact):
    """Récupère le modèle quelle que soit la convention de clé."""
    return artefact.get("modele") or artefact.get("model")


# ============================================================================
# Sidebar — Navigation
# ============================================================================
st.sidebar.title("🎯 ML Dashboard")
st.sidebar.markdown("**Projet M2 CDSD — ISM Dakar**")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    ["📊 Vue d'ensemble", "🚨 Prédiction fraude", "👥 Segmentation client"],
)

st.sidebar.markdown("---")
st.sidebar.markdown("### État des modèles")
if fraud_artefact:
    st.sidebar.success("✅ Modèle fraude chargé")
else:
    st.sidebar.error("❌ Modèle fraude manquant")
if seg_artefact:
    st.sidebar.success("✅ Modèle segmentation chargé")
else:
    st.sidebar.error("❌ Modèle segmentation manquant")


# ============================================================================
# PAGE 1 — VUE D'ENSEMBLE
# ============================================================================
if page == "📊 Vue d'ensemble":
    st.title("📊 Vue d'ensemble du projet")
    st.markdown(
        "Ce projet industrialise deux modèles de Machine Learning pour une "
        "entreprise financière et marketing :\n\n"
        "- **Détection de fraude bancaire** (Machine Learning supervisé)\n"
        "- **Segmentation client** (Clustering non supervisé)"
    )

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🚨 Modèle 1 — Détection de fraude")
        if fraud_artefact:
            metrics = fraud_artefact.get("metrics_at_threshold", {})
            st.metric("Algorithme", "XGBoost")
            mcol1, mcol2 = st.columns(2)
            with mcol1:
                st.metric("AUPRC", f"{metrics.get('auprc', 0):.3f}")
                st.metric("Precision", f"{metrics.get('precision', 0):.3f}")
            with mcol2:
                st.metric("Recall", f"{metrics.get('recall', 0):.3f}")
                st.metric("F2-score", f"{metrics.get('f2', 0):.3f}")
            st.info(
                f"**Seuil de décision optimisé** : "
                f"{fraud_artefact['threshold_optimise']:.4f}\n\n"
                f"**Critère** : {fraud_artefact['threshold_criterion']}"
            )
        else:
            st.warning("Modèle non chargé")

    with col2:
        st.subheader("👥 Modèle 2 — Segmentation client")
        if seg_artefact:
            metrics = seg_artefact.get("metrics", {})
            st.metric("Algorithme", "GMM (Gaussian Mixture Models)")
            st.metric("Nombre de clusters", seg_artefact.get("n_clusters", 4))
            mcol1, mcol2 = st.columns(2)
            with mcol1:
                st.metric("Silhouette ↑", f"{metrics.get('silhouette', 0):.3f}")
                st.metric("Davies-Bouldin ↓", f"{metrics.get('davies_bouldin', 0):.3f}")
            with mcol2:
                st.metric("Calinski-Harabasz ↑", f"{metrics.get('calinski_harabasz', 0):.0f}")

            st.markdown("**Segments identifiés** :")
            for cid, name in seg_artefact.get("cluster_to_segment", {}).items():
                st.markdown(f"- Cluster {cid} → {name}")
        else:
            st.warning("Modèle non chargé")

    st.markdown("---")
    st.subheader("Architecture du projet")
    st.code(
        """
projet-ml-m2cdsd/
├── notebooks/          # Analyses Jupyter (EDA, modélisation, évaluation)
├── models/             # Modèles sérialisés (.joblib)
├── api/                # API FastAPI (REST) — sert les modèles
├── dashboard/          # Ce dashboard Streamlit
├── docs/               # Architecture MLOps, rapport technique
├── tests/              # Tests unitaires
└── .github/workflows/  # CI/CD GitHub Actions
        """,
        language="text",
    )


# ============================================================================
# PAGE 2 — PRÉDICTION FRAUDE
# ============================================================================
elif page == "🚨 Prédiction fraude":
    st.title("🚨 Prédiction de fraude bancaire")
    st.markdown(
        "Saisis les informations d'une transaction pour évaluer son risque de fraude."
    )

    if not fraud_artefact:
        st.error("Le modèle de fraude n'est pas chargé. Vérifie `models/`.")
        st.stop()

    model = get_model(fraud_artefact)
    feature_names = fraud_artefact["feature_names"]
    threshold = fraud_artefact["threshold_optimise"]

    with st.form("fraud_form"):
        col1, col2 = st.columns(2)
        with col1:
            step = st.number_input("Step (heure)", min_value=0, value=1)
            tx_type = st.selectbox(
                "Type de transaction",
                ["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"],
            )
            amount = st.number_input("Montant (€)", min_value=0.0, value=10000.0, step=100.0)
        with col2:
            old_org = st.number_input("Solde émetteur AVANT", min_value=0.0, value=10000.0)
            new_org = st.number_input("Solde émetteur APRÈS", min_value=0.0, value=0.0)
            old_dest = st.number_input("Solde destinataire AVANT", min_value=0.0, value=0.0)
            new_dest = st.number_input("Solde destinataire APRÈS", min_value=0.0, value=0.0)

        submitted = st.form_submit_button("🔍 Évaluer la transaction", type="primary")

    if submitted:
        # Reproduire le feature engineering
        row = {
            "step": step, "amount": amount,
            "oldbalanceOrg": old_org, "newbalanceOrig": new_org,
            "oldbalanceDest": old_dest, "newbalanceDest": new_dest,
            "diff_solde_origine": old_org - new_org,
            "diff_solde_dest": new_dest - old_dest,
            "solde_origine_vide": int(new_org == 0),
            "dest_pas_recu": int(amount > 0 and new_dest == old_dest),
            "type_CASH_IN":   int(tx_type == "CASH_IN"),
            "type_CASH_OUT":  int(tx_type == "CASH_OUT"),
            "type_DEBIT":     int(tx_type == "DEBIT"),
            "type_PAYMENT":   int(tx_type == "PAYMENT"),
            "type_TRANSFER":  int(tx_type == "TRANSFER"),
        }
        X = pd.DataFrame([{c: row.get(c, 0) for c in feature_names}])

        proba = float(model.predict_proba(X)[0, 1])
        is_fraud = proba >= threshold

        # Affichage du résultat
        st.markdown("---")
        st.subheader("Résultat")

        col1, col2, col3 = st.columns(3)
        with col1:
            if is_fraud:
                st.error(f"🚨 **FRAUDE DÉTECTÉE**")
            else:
                st.success(f"✅ **Transaction OK**")

        with col2:
            st.metric("Probabilité de fraude", f"{proba*100:.2f}%")

        with col3:
            st.metric("Seuil de décision", f"{threshold*100:.2f}%")

        # Niveau de risque
        if proba < 0.1:
            risk_color, risk = "🟢", "FAIBLE"
        elif proba < 0.5:
            risk_color, risk = "🟡", "MOYEN"
        elif proba < 0.85:
            risk_color, risk = "🟠", "ÉLEVÉ"
        else:
            risk_color, risk = "🔴", "CRITIQUE"

        st.markdown(f"### Niveau de risque : {risk_color} **{risk}**")
        st.progress(proba)


# ============================================================================
# PAGE 3 — SEGMENTATION CLIENT
# ============================================================================
elif page == "👥 Segmentation client":
    st.title("👥 Segmentation client")
    st.markdown(
        "Saisis le profil d'un client pour identifier son segment marketing."
    )

    if not seg_artefact:
        st.error("Le modèle de segmentation n'est pas chargé. Vérifie `models/`.")
        st.stop()

    model = get_model(seg_artefact)
    scaler = seg_artefact["scaler"]
    feature_names = seg_artefact["feature_names"]
    cluster_to_segment = seg_artefact["cluster_to_segment"]

    with st.form("segment_form"):
        st.markdown("### Profil démographique")
        col1, col2, col3 = st.columns(3)
        with col1:
            year_birth = st.number_input("Année de naissance", 1940, 2010, 1975)
            income = st.number_input("Revenu annuel (€)", 0, 200000, 55000, step=1000)
        with col2:
            education = st.selectbox(
                "Éducation",
                ["Basic", "2n Cycle", "Graduation", "Master", "PhD"],
                index=2,
            )
            marital = st.selectbox(
                "Statut marital",
                ["Single", "Together", "Married", "Divorced", "Widow"],
                index=2,
            )
        with col3:
            kidhome = st.number_input("Nb enfants < 13 ans", 0, 5, 0)
            teenhome = st.number_input("Nb adolescents", 0, 5, 0)

        st.markdown("### Comportement d'achat")
        col1, col2 = st.columns(2)
        with col1:
            dt_customer_days = st.slider("Ancienneté (jours)", 0, 1500, 500)
            recency = st.slider("Jours depuis dernier achat", 0, 99, 30)
        with col2:
            st.markdown("**Dépenses par catégorie (€ sur 2 ans)**")
            mnt_wines = st.number_input("Vins", 0, 2000, 300)
            mnt_meat = st.number_input("Viande", 0, 2000, 200)

        col1, col2, col3 = st.columns(3)
        with col1:
            mnt_fruits = st.number_input("Fruits", 0, 500, 30)
            mnt_fish = st.number_input("Poisson", 0, 500, 50)
        with col2:
            mnt_sweet = st.number_input("Sucreries", 0, 500, 30)
            mnt_gold = st.number_input("Premium (or)", 0, 500, 40)
        with col3:
            st.markdown("&nbsp;")

        st.markdown("### Canaux d'achat")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            num_deals = st.number_input("Achats promo", 0, 20, 2)
        with col2:
            num_web = st.number_input("Achats web", 0, 30, 4)
        with col3:
            num_catalog = st.number_input("Catalogue", 0, 30, 3)
        with col4:
            num_store = st.number_input("Magasin", 0, 30, 5)
        num_web_visits = st.slider("Visites web / mois", 0, 20, 5)

        st.markdown("### Réponses aux campagnes")
        col1, col2, col3 = st.columns(3)
        with col1:
            cmp1 = st.checkbox("Campagne 1")
            cmp2 = st.checkbox("Campagne 2")
        with col2:
            cmp3 = st.checkbox("Campagne 3")
            cmp4 = st.checkbox("Campagne 4")
        with col3:
            cmp5 = st.checkbox("Campagne 5")
            response = st.checkbox("Dernière campagne")
            complain = st.checkbox("A réclamé")

        submitted = st.form_submit_button("🎯 Identifier le segment", type="primary")

    if submitted:
        # Reproduire le feature engineering
        has_partner = int(marital in ("Together", "Married"))
        children = kidhome + teenhome
        edu_map = {"Basic": "Undergrad", "2n Cycle": "Undergrad",
                   "Graduation": "Graduate", "Master": "Postgraduate", "PhD": "Postgraduate"}
        edu_group = edu_map[education]

        row = {
            "Income": income, "Recency": recency,
            "MntWines": mnt_wines, "MntFruits": mnt_fruits,
            "MntMeatProducts": mnt_meat, "MntFishProducts": mnt_fish,
            "MntSweetProducts": mnt_sweet, "MntGoldProds": mnt_gold,
            "NumDealsPurchases": num_deals, "NumWebPurchases": num_web,
            "NumCatalogPurchases": num_catalog, "NumStorePurchases": num_store,
            "NumWebVisitsMonth": num_web_visits,
            "AcceptedCmp3": int(cmp3), "AcceptedCmp4": int(cmp4),
            "AcceptedCmp5": int(cmp5), "AcceptedCmp1": int(cmp1),
            "AcceptedCmp2": int(cmp2), "Complain": int(complain),
            "Response": int(response),
            "Age": 2014 - year_birth, "Children": children,
            "Has_Children": int(children > 0),
            "Family_Size": children + has_partner + 1,
            "Total_Spent": mnt_wines + mnt_fruits + mnt_meat + mnt_fish + mnt_sweet + mnt_gold,
            "Total_Purchases": num_deals + num_web + num_catalog + num_store,
            "Total_AcceptedCmps": int(cmp1)+int(cmp2)+int(cmp3)+int(cmp4)+int(cmp5)+int(response),
            "Customer_Days": dt_customer_days, "Has_Partner": has_partner,
            "Education_Group_Postgraduate": int(edu_group == "Postgraduate"),
            "Education_Group_Undergrad":    int(edu_group == "Undergrad"),
        }
        X = pd.DataFrame([{col: row.get(col, 0) for col in feature_names}])
        X_scaled = scaler.transform(X)

        cluster_id = int(model.predict(X_scaled)[0])
        probas = model.predict_proba(X_scaled)[0]

        st.markdown("---")
        st.subheader("Résultat")

        segment = cluster_to_segment.get(cluster_id, f"Cluster {cluster_id}")

        col1, col2 = st.columns([2, 1])
        with col1:
            st.success(f"### 🎯 Segment identifié : **{segment}**")
        with col2:
            confidence = float(probas.max())
            st.metric("Confiance", f"{confidence*100:.1f}%")

        st.markdown("#### Probabilités par segment")
        proba_df = pd.DataFrame({
            "Segment": [cluster_to_segment.get(i, f"Cluster {i}") for i in range(len(probas))],
            "Probabilité": [round(float(p), 4) for p in probas],
        }).sort_values("Probabilité", ascending=False)
        st.bar_chart(proba_df.set_index("Segment"))

        # Recommandations métier
        recommandations = {
            "Premium": [
                "🎯 Fidélisation VIP, programmes exclusifs",
                "🍷 Promotion produits premium",
                "❌ Pas de remises agressives (dévalorise l'image)",
            ],
            "Famille": [
                "🛒 Offres packs famille, lots groupés",
                "🎉 Campagnes saisonnières (rentrée, fêtes)",
                "👶 Programmes fidélité avec récompenses tangibles",
            ],
            "Promo": [
                "💸 Coupons et codes de réduction",
                "🔔 Newsletter promotionnelle hebdomadaire",
                "📊 Cibler lors des soldes",
            ],
            "Dormant": [
                "📧 Campagne win-back ciblée",
                "❓ Enquête de satisfaction",
                "📞 Contact direct si valeur historique élevée",
            ],
        }
        reco_key = None
        for k in recommandations:
            if k.lower() in segment.lower():
                reco_key = k
                break
        if reco_key:
            st.markdown(f"#### 📋 Recommandations marketing ({reco_key})")
            for r in recommandations[reco_key]:
                st.markdown(f"- {r}")
