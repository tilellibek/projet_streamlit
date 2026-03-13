import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "loan_data.csv"
LR_PATH = BASE_DIR / "logistic_regression.pkl"
RF_PATH = BASE_DIR / "random_forest.pkl"
SCALER_PATH = BASE_DIR / "scaler.pkl"
META_PATH = BASE_DIR / "metadata.json"

st.set_page_config(
    page_title="Loan Approval Predictor",
    page_icon="📊",
    layout="wide",
)


@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    return df


@st.cache_data
def load_metadata() -> dict:
    with open(META_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource
def load_models():
    lr_model = joblib.load(LR_PATH)
    rf_model = joblib.load(RF_PATH)
    scaler = joblib.load(SCALER_PATH)
    return lr_model, rf_model, scaler


def monthly_payment_estimate(loan_amount_k: float, term_months: float) -> float:
    if term_months <= 0:
        return 0.0
    return float(loan_amount_k) / float(term_months)


def prepare_features(raw_df: pd.DataFrame, feature_names: list[str]) -> pd.DataFrame:
    df = raw_df.copy()

    # Basic cleaning / defaults
    df["Dependents"] = (
        df["Dependents"]
        .astype(str)
        .replace({"3+": "3", "nan": "0", "None": "0"})
    )
    df["Dependents"] = pd.to_numeric(df["Dependents"], errors="coerce").fillna(0).astype(int)

    df["Education"] = df["Education"].map({"Graduate": 1, "Not Graduate": 0}).fillna(0).astype(int)

    numeric_cols = [
        "ApplicantIncome",
        "CoapplicantIncome",
        "LoanAmount",
        "Loan_Amount_Term",
        "Credit_History",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    df["TotalIncome"] = df["ApplicantIncome"] + df["CoapplicantIncome"]
    df["LoanAmountToIncome"] = np.where(
        df["TotalIncome"] > 0,
        df["LoanAmount"] / df["TotalIncome"],
        0,
    )
    df["EMI"] = np.where(
        df["Loan_Amount_Term"] > 0,
        df["LoanAmount"] / df["Loan_Amount_Term"],
        0,
    )
    df["EMIToIncome"] = np.where(df["TotalIncome"] > 0, df["EMI"] / df["TotalIncome"], 0)
    df["Log_LoanAmount"] = np.log1p(df["LoanAmount"])
    df["Log_TotalIncome"] = np.log1p(df["TotalIncome"])
    df["Has_Coapplicant"] = (df["CoapplicantIncome"] > 0).astype(int)
    df["Area_Semiurban"] = (df["Property_Area"] == "Semiurban").astype(int)
    df["Area_Urban"] = (df["Property_Area"] == "Urban").astype(int)
    df["Gender_Male"] = (df["Gender"] == "Male").astype(int)
    df["Married_Yes"] = (df["Married"] == "Yes").astype(int)
    df["SelfEmployed_Yes"] = (df["Self_Employed"] == "Yes").astype(int)

    for col in feature_names:
        if col not in df.columns:
            df[col] = 0

    return df[feature_names]


@st.cache_data
def build_eval_table(df: pd.DataFrame, feature_names: list[str]) -> pd.DataFrame:
    X = prepare_features(df, feature_names)
    y = df["Loan_Status"].map({"Y": 1, "N": 0}).astype(int)
    eval_df = X.copy()
    eval_df["target"] = y
    return eval_df


def get_model_and_scores(model_name: str, lr_model, rf_model, scaler, X: pd.DataFrame):
    if model_name == "Logistic Regression":
        X_used = scaler.transform(X)
        model = lr_model
    else:
        X_used = X
        model = rf_model

    pred = model.predict(X_used)
    proba = model.predict_proba(X_used)[:, 1]
    return model, X_used, pred, proba


def local_explanation(input_row: pd.DataFrame, model_name: str, model, scaler, feature_names: list[str]) -> pd.DataFrame:
    if model_name == "Logistic Regression":
        scaled = scaler.transform(input_row)[0]
        impacts = scaled * model.coef_[0]
    else:
        base = input_row.iloc[0].values.astype(float)
        impacts = base * model.feature_importances_

    impact_df = pd.DataFrame({
        "Feature": feature_names,
        "Impact": impacts,
    })
    impact_df["AbsImpact"] = impact_df["Impact"].abs()
    return impact_df.sort_values("AbsImpact", ascending=False).head(5)


# ---------- Load resources ----------
meta = load_metadata()
feature_names = meta["feature_names"]
lr_model, rf_model, scaler = load_models()
df = load_data()
eval_df = build_eval_table(df, feature_names)
X_eval = eval_df[feature_names]
y_eval = eval_df["target"]


# ---------- Sidebar ----------
st.sidebar.title("🏦 Loan Approval App")
st.sidebar.caption("Exploration, prédiction et performance")
selected_model = st.sidebar.selectbox(
    "Choisir un modèle",
    ["Logistic Regression", "Random Forest"],
)

income_min = int(df["ApplicantIncome"].min())
income_max = int(df["ApplicantIncome"].max())
selected_income = st.sidebar.slider(
    "Filtre revenu du demandeur",
    min_value=income_min,
    max_value=income_max,
    value=(income_min, income_max),
)
edu_filter = st.sidebar.selectbox(
    "Filtre éducation",
    ["Tous", "Graduate", "Not Graduate"],
)

with st.sidebar.expander("À propos"):
    st.write(
        "Application Streamlit basée sur un dataset de prêts, avec deux modèles de classification "
        "et des visualisations interactives Plotly."
    )
    st.write(f"Jeu de données : {len(df)} lignes")
    st.write(f"Nombre de features modèle : {meta['n_features']}")

mask = df["ApplicantIncome"].between(*selected_income)
if edu_filter != "Tous":
    mask &= df["Education"] == edu_filter
filtered_df = df.loc[mask].copy()
if filtered_df.empty:
    filtered_df = df.copy()
    st.sidebar.warning("Aucune ligne avec ces filtres. Affichage du dataset complet.")


# ---------- Title ----------
st.title("📊 Application web pour visualiser les données")
st.info(
    "Cette app permet d'explorer les données, de prédire l'approbation d'un prêt et d'évaluer les performances des modèles."
)

explore_tab, predict_tab, perf_tab = st.tabs([
    "🔎 Exploration des données",
    "🤖 Prédiction",
    "📈 Performance du modèle",
])


# ---------- Tab 1: Exploration ----------
with explore_tab:
    st.subheader("Vue d'ensemble du dataset")
    c1, c2, c3, c4 = st.columns(4)

    approval_rate = (filtered_df["Loan_Status"] == "Y").mean() * 100
    avg_loan = filtered_df["LoanAmount"].mean()
    avg_income = filtered_df["ApplicantIncome"].mean()

    c1.metric("Demandes", f"{len(filtered_df)}")
    c2.metric("Taux d'approbation", f"{approval_rate:.1f}%")
    c3.metric("Montant moyen du prêt", f"{avg_loan:.1f}")
    c4.metric("Revenu moyen", f"{avg_income:.1f}")

    st.markdown("### Aperçu des données")
    st.dataframe(filtered_df, use_container_width=True)

    st.markdown("### Distributions")
    col1, col2 = st.columns(2)

    with col1:
        fig_income = px.histogram(
            filtered_df,
            x="ApplicantIncome",
            nbins=30,
            title="Distribution des revenus du demandeur",
        )
        st.plotly_chart(fig_income, use_container_width=True)

    with col2:
        fig_loan = px.box(
            filtered_df,
            y="LoanAmount",
            title="Distribution des montants de prêt",
        )
        st.plotly_chart(fig_loan, use_container_width=True)

    st.markdown("### Analyses")
    col3, col4 = st.columns(2)

    with col3:
        approval_by_edu = (
            filtered_df.assign(Loan_Status_Num=(filtered_df["Loan_Status"] == "Y").astype(int))
            .groupby("Education", as_index=False)["Loan_Status_Num"]
            .mean()
        )
        approval_by_edu["Loan_Status_Num"] *= 100
        fig_bar = px.bar(
            approval_by_edu,
            x="Education",
            y="Loan_Status_Num",
            title="Taux d'approbation par niveau d'éducation",
            labels={"Loan_Status_Num": "Taux (%)"},
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with col4:
        status_counts = filtered_df["Loan_Status"].map({"Y": "Approved", "N": "Rejected"}).value_counts()
        fig_pie = px.pie(
            values=status_counts.values,
            names=status_counts.index,
            title="Répartition Approved / Rejected",
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    st.markdown("### Corrélations")
    corr_source = prepare_features(filtered_df, feature_names).copy()
    corr = corr_source.corr(numeric_only=True)
    fig_heat = go.Figure(
        data=go.Heatmap(
            z=corr.values,
            x=corr.columns,
            y=corr.columns,
            hoverongaps=False,
        )
    )
    fig_heat.update_layout(title="Heatmap de corrélation")
    st.plotly_chart(fig_heat, use_container_width=True)


# ---------- Tab 2: Prediction ----------
with predict_tab:
    st.subheader("Formulaire de prédiction")

    with st.form("prediction_form"):
        col1, col2 = st.columns(2)

        with col1:
            applicant_income = st.number_input("Revenu demandeur", min_value=0.0, value=5000.0, step=100.0)
            coapplicant_income = st.number_input("Revenu co-demandeur", min_value=0.0, value=0.0, step=100.0)
            loan_amount = st.number_input("Montant du prêt", min_value=1.0, value=128.0, step=1.0)
            loan_term = st.number_input("Durée du prêt (mois)", min_value=1.0, value=360.0, step=1.0)
            dependents = st.selectbox("Nombre de dépendants", [0, 1, 2, 3])

        with col2:
            credit_history = st.selectbox("Historique de crédit", [1, 0], format_func=lambda x: "Bon (1)" if x == 1 else "Mauvais (0)")
            education = st.selectbox("Éducation", ["Graduate", "Not Graduate"])
            married = st.selectbox("Marié(e)", ["Yes", "No"])
            self_employed = st.selectbox("Travailleur indépendant", ["No", "Yes"])
            property_area = st.selectbox("Zone géographique", ["Urban", "Semiurban", "Rural"])
            gender = st.selectbox("Genre", ["Male", "Female"])

        submitted = st.form_submit_button("Prédire l'approbation")

    if submitted:
        warnings = []
        if applicant_income < 1000:
            warnings.append("Le revenu du demandeur semble faible.")
        if loan_amount > applicant_income:
            warnings.append("Le montant demandé est supérieur au revenu mensuel du demandeur.")
        if loan_amount / max(applicant_income + coapplicant_income, 1) > 0.5:
            warnings.append("Le ratio prêt / revenu paraît élevé.")

        if warnings:
            for item in warnings:
                st.warning(item)

        raw_input = pd.DataFrame([
            {
                "Gender": gender,
                "Married": married,
                "Dependents": dependents,
                "Education": education,
                "Self_Employed": self_employed,
                "ApplicantIncome": applicant_income,
                "CoapplicantIncome": coapplicant_income,
                "LoanAmount": loan_amount,
                "Loan_Amount_Term": loan_term,
                "Credit_History": credit_history,
                "Property_Area": property_area,
            }
        ])

        input_features = prepare_features(raw_input, feature_names)

        if selected_model == "Logistic Regression":
            input_used = scaler.transform(input_features)
            prediction = lr_model.predict(input_used)[0]
            proba = lr_model.predict_proba(input_used)[0, 1]
            model_used = lr_model
        else:
            input_used = input_features
            prediction = rf_model.predict(input_used)[0]
            proba = rf_model.predict_proba(input_used)[0, 1]
            model_used = rf_model

        st.markdown("---")
        st.subheader("Résultat de la prédiction")
        if prediction == 1:
            st.success(f"✅ Prêt approuvé — probabilité : {proba:.1%}")
        else:
            st.error(f"❌ Prêt refusé — probabilité d'approbation : {proba:.1%}")

        st.progress(float(proba))

        top_impacts = local_explanation(input_features, selected_model, model_used, scaler, feature_names)
        fig_local = px.bar(
            top_impacts.sort_values("Impact"),
            x="Impact",
            y="Feature",
            orientation="h",
            title="Top 5 des variables les plus influentes",
        )
        st.plotly_chart(fig_local, use_container_width=True)

        with st.expander("Voir les features préparées"):
            st.dataframe(input_features, use_container_width=True)


# ---------- Tab 3: Performance ----------
with perf_tab:
    st.subheader("Évaluation du modèle")

    model, _, y_pred, y_proba = get_model_and_scores(selected_model, lr_model, rf_model, scaler, X_eval)

    acc = accuracy_score(y_eval, y_pred)
    prec = precision_score(y_eval, y_pred, zero_division=0)
    rec = recall_score(y_eval, y_pred, zero_division=0)
    f1 = f1_score(y_eval, y_pred, zero_division=0)
    fpr, tpr, _ = roc_curve(y_eval, y_proba)
    roc_auc = auc(fpr, tpr)

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Accuracy", f"{acc:.2%}")
    m2.metric("Precision", f"{prec:.2%}")
    m3.metric("Recall", f"{rec:.2%}")
    m4.metric("F1-score", f"{f1:.2%}")
    m5.metric("AUC", f"{roc_auc:.3f}")

    col1, col2 = st.columns(2)

    with col1:
        cm = confusion_matrix(y_eval, y_pred)
        fig_cm = go.Figure(
            data=go.Heatmap(
                z=cm,
                x=["Prédit N", "Prédit Y"],
                y=["Réel N", "Réel Y"],
                text=cm,
                texttemplate="%{text}",
            )
        )
        fig_cm.update_layout(title="Matrice de confusion")
        st.plotly_chart(fig_cm, use_container_width=True)

    with col2:
        fig_roc = go.Figure()
        fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"ROC (AUC={roc_auc:.3f})"))
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Aléatoire", line=dict(dash="dash")))
        fig_roc.update_layout(
            title="Courbe ROC",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            yaxis_range=[0, 1],
            xaxis_range=[0, 1],
        )
        st.plotly_chart(fig_roc, use_container_width=True)

    st.markdown("### Importance globale des variables")
    if selected_model == "Logistic Regression":
        importance = np.abs(lr_model.coef_[0])
    else:
        importance = rf_model.feature_importances_

    feat_imp = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importance,
    }).sort_values("Importance", ascending=False).head(10)

    fig_imp = px.bar(
        feat_imp.sort_values("Importance"),
        x="Importance",
        y="Feature",
        orientation="h",
        title="Top 10 des features les plus importantes",
    )
    st.plotly_chart(fig_imp, use_container_width=True)

    with st.expander("Métriques enregistrées dans metadata.json"):
        key = "logistic_regression" if selected_model == "Logistic Regression" else "random_forest"
        st.json(meta["models"][key])

st.markdown("---")
st.caption("Version démo — projet Streamlit / ML Loan Approval")
