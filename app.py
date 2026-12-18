import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, confusion_matrix
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Configuração da Página
st.set_page_config(
    page_title="Análise Preditiva de Churn",
    page_icon="📉",
    layout="wide"
)

# 1. Geração de Dataset Sintético Realista (Cacheado)
@st.cache_data
def gerar_dataset_exemplo(n_samples=1000, seed=42):
    np.random.seed(seed)
    
    cliente_id = [f"CLI-{str(i).zfill(4)}" for i in range(1, n_samples + 1)]
    tempo_contrato_meses = np.random.randint(1, 61, size=n_samples)
    tipo_contrato = np.random.choice(
        ["Mensal", "Anual", "Bienal"], size=n_samples, p=[0.55, 0.25, 0.20]
    )
    plano = np.random.choice(
        ["Básico", "Intermediário", "Enterprise"], size=n_samples, p=[0.45, 0.35, 0.20]
    )
    chamados_suporte = np.random.poisson(lam=2.2, size=n_samples)
    fatura_mensal = np.where(
        plano == "Básico", np.random.uniform(79, 149, n_samples),
        np.where(plano == "Intermediário", np.random.uniform(150, 349, n_samples),
                 np.random.uniform(350, 899, n_samples))
    ).round(2)
    atraso_pagamento_dias = np.random.choice(
        [0, 5, 10, 20, 30], size=n_samples, p=[0.65, 0.15, 0.10, 0.06, 0.04]
    )

    logit = (
        -2.2
        + np.where(tipo_contrato == "Mensal", 1.4, np.where(tipo_contrato == "Anual", -0.6, -1.5))
        + (chamados_suporte * 0.45)
        + (atraso_pagamento_dias * 0.07)
        - (tempo_contrato_meses * 0.04)
        + (fatura_mensal * 0.0015)
    )
    prob_churn = 1 / (1 + np.exp(-logit))
    churn = (np.random.rand(n_samples) < prob_churn).astype(int)

    return pd.DataFrame({
        "ID_Cliente": cliente_id,
        "Tempo_Contrato_Meses": tempo_contrato_meses,
        "Tipo_Contrato": tipo_contrato,
        "Plano": plano,
        "Fatura_Mensal": fatura_mensal,
        "Chamados_Suporte": chamados_suporte,
        "Atraso_Pagamento_Dias": atraso_pagamento_dias,
        "Churn": churn
    })

# 2. Treinamento do Modelo (Random Forest Pipeline)
@st.cache_resource
def treinar_modelo(df):
    X = df.drop(columns=["ID_Cliente", "Churn"], errors="ignore")
    y = df["Churn"]

    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )

    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42, class_weight="balanced"))
    ])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_proba)

    ohe_names = model.named_steps["preprocessor"].named_transformers_["cat"].get_feature_names_out(cat_cols) if cat_cols else []
    feature_names = num_cols + list(ohe_names)
    importances = model.named_steps["classifier"].feature_importances_
    feat_df = pd.DataFrame({"Variável": feature_names, "Importância": importances}).sort_values(by="Importância", ascending=True)

    return model, auc, confusion_matrix(y_test, y_pred), feat_df

# 3. Interface Lateral
st.sidebar.header("⚙️ Configurações de Dados")
fonte_dados = st.sidebar.radio("Fonte dos dados:", ["Usar Dataset de Exemplo", "Upload de CSV"])

if fonte_dados == "Upload de CSV":
    arquivo = st.sidebar.file_uploader("Envie seu arquivo CSV", type=["csv"])
    if arquivo:
        df = pd.read_csv(arquivo)
    else:
        st.info("Envie um arquivo CSV com a coluna `Churn` (0 ou 1) ou alterne para o dataset de exemplo.")
        st.stop()
else:
    df = gerar_dataset_exemplo()

csv_download = df.to_csv(index=False).encode("utf-8")
st.sidebar.download_button(
    label="📥 Baixar Dataset Exemplo (.csv)",
    data=csv_download,
    file_name="dataset_churn_exemplo.csv",
    mime="text/csv"
)

st.sidebar.markdown("---")
st.sidebar.header("🔍 Filtros da Base")
contratos_sel = st.sidebar.multiselect("Tipo de Contrato", options=df["Tipo_Contrato"].unique(), default=df["Tipo_Contrato"].unique())
planos_sel = st.sidebar.multiselect("Plano", options=df["Plano"].unique(), default=df["Plano"].unique())

df_filtrado = df[(df["Tipo_Contrato"].isin(contratos_sel)) & (df["Plano"].isin(planos_sel))].copy()

modelo, auc_score, cm, feat_df = treinar_modelo(df)
df_filtrado["Prob_Churn"] = modelo.predict_proba(df_filtrado.drop(columns=["ID_Cliente", "Churn"], errors="ignore"))[:, 1]
df_filtrado["Risco"] = pd.cut(df_filtrado["Prob_Churn"], bins=[-0.01, 0.35, 0.65, 1.0], labels=["Baixo", "Médio", "Alto"])

# 4. Cabeçalho e KPIs
st.title("📉 Dashboard de Análise Preditiva de Churn")
