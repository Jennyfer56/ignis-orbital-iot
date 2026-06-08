"""
Dashboard Ignis Orbital - Monitoramento de Risco de Queimadas (IoT / ML)
=========================================================================

Interface analítica da solução. Cumpre o requisito de "visualização dos
resultados em dashboard" da trilha de Machine Learning.

Execução:
    streamlit run dashboard/app.py

Abas:
  1. Visão Geral  -> mapa dos focos por risco + distribuição dos dados
  2. Desempenho   -> métricas do modelo, matriz de confusão, importância
  3. Prever Risco -> classifica um novo foco em tempo real
"""

import json
import os
import sys
import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.tratamento import carregar_dados, tratar
from src.prever import prever_risco

st.set_page_config(page_title="Ignis Orbital | Risco de Queimadas",
                   page_icon="🔥", layout="wide")

CORES_RISCO = {"BAIXO": "#2e9e4f", "MEDIO": "#e8b800",
               "ALTO": "#e8650a", "CRITICO": "#c4121a"}
BIOMAS = ["Amazonia", "Cerrado", "Pantanal", "MataAtlantica", "Caatinga", "Pampa"]


@st.cache_data
def get_dados():
    return tratar(carregar_dados())


@st.cache_data
def get_metricas():
    with open("modelo/metricas.json", encoding="utf-8") as f:
        return json.load(f)


# ----------------------------- Cabeçalho ---------------------------------
st.title("🔥 Ignis Orbital — Monitoramento Orbital de Queimadas")
st.caption("Classificação do risco de alastramento de focos de calor "
           "detectados por satélite (NASA FIRMS / INPE) · Machine Learning")

df = get_dados()
metricas = get_metricas()

aba1, aba2, aba3 = st.tabs(["🛰️ Visão Geral", "📊 Desempenho do Modelo",
                            "🎯 Prever Risco"])

# ============================= ABA 1 =====================================
with aba1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Focos monitorados", f"{len(df):,}".replace(",", "."))
    c2.metric("Biomas", df["bioma"].nunique())
    c3.metric("Risco CRÍTICO", f"{(df['grau_risco'] == 'CRITICO').mean() * 100:.0f}%")
    c4.metric("Temp. média", f"{df['temperatura_k'].mean():.0f} K")

    st.subheader("Distribuição geográfica dos focos por grau de risco")
    fig_mapa = px.scatter_map(
        df, lat="latitude", lon="longitude", color="grau_risco",
        color_discrete_map=CORES_RISCO,
        category_orders={"grau_risco": ["BAIXO", "MEDIO", "ALTO", "CRITICO"]},
        hover_data=["bioma", "temperatura_k", "frp_mw"],
        zoom=3, height=520, map_style="carto-positron",
    )
    fig_mapa.update_layout(margin=dict(l=0, r=0, t=0, b=0))
    st.plotly_chart(fig_mapa, use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Focos por grau de risco")
        cont = df["grau_risco"].value_counts().reindex(
            ["BAIXO", "MEDIO", "ALTO", "CRITICO"])
        fig = px.bar(cont, color=cont.index, color_discrete_map=CORES_RISCO)
        fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="Focos")
        st.plotly_chart(fig, use_container_width=True)
    with col_b:
        st.subheader("Risco por bioma")
        tab = (df.groupby(["bioma", "grau_risco"]).size()
               .reset_index(name="qtd"))
        fig = px.bar(tab, x="bioma", y="qtd", color="grau_risco",
                     color_discrete_map=CORES_RISCO,
                     category_orders={"grau_risco":
                                      ["BAIXO", "MEDIO", "ALTO", "CRITICO"]})
        fig.update_layout(xaxis_title="", yaxis_title="Focos")
        st.plotly_chart(fig, use_container_width=True)

# ============================= ABA 2 =====================================
with aba2:
    st.subheader("Desempenho do classificador de risco")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Acurácia (modelo)", f"{metricas['acuracia_modelo'] * 100:.1f}%")
    c2.metric("F1 macro", f"{metricas['f1_macro']:.3f}")
    c3.metric("Regra simples (baseline)",
              f"{metricas['acuracia_baseline_regra'] * 100:.1f}%")
    c4.metric("Ganho do ML", f"+{metricas['ganho_ml_pp']:.1f} p.p.",
              help="Quanto o modelo treinado supera uma regra baseada só na temperatura")

    st.info(
        f"O modelo de Machine Learning (Random Forest) acerta "
        f"**{metricas['acuracia_modelo'] * 100:.1f}%** dos focos, contra "
        f"**{metricas['acuracia_baseline_regra'] * 100:.1f}%** de uma regra que "
        f"olha só a temperatura. Validação cruzada (5-fold): "
        f"**{metricas['cv_acuracia_media'] * 100:.1f}%** "
        f"(± {metricas['cv_acuracia_std'] * 100:.1f}). Isso comprova que o risco "
        f"depende da combinação de várias variáveis, não de um limiar fixo."
    )

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Matriz de confusão**")
        if os.path.exists("modelo/matriz_confusao.png"):
            st.image("modelo/matriz_confusao.png")
    with col_b:
        st.markdown("**Variáveis mais relevantes**")
        if os.path.exists("modelo/importancia_features.png"):
            st.image("modelo/importancia_features.png")

# ============================= ABA 3 =====================================
with aba3:
    st.subheader("Classificar um novo foco de calor")
    st.caption("Simula a leitura de um satélite e classifica o risco em tempo real.")

    col1, col2, col3 = st.columns(3)
    with col1:
        bioma = st.selectbox("Bioma", BIOMAS)
        crit = {"Amazonia": 9, "Cerrado": 7, "Pantanal": 8,
                "MataAtlantica": 8, "Caatinga": 6, "Pampa": 5}[bioma]
        sensor = st.selectbox("Sensor", ["MODIS", "VIIRS"])
        temp = st.slider("Temperatura de brilho (K)", 300.0, 420.0, 350.0)
    with col2:
        frp = st.slider("FRP — intensidade (MW)", 0.0, 350.0, 80.0)
        umidade = st.slider("Umidade do ar (%)", 5.0, 98.0, 40.0)
        dias_seco = st.slider("Dias sem chuva", 0, 60, 15)
        ndvi = st.slider("NDVI — vegetação (combustível)", 0.05, 0.95, 0.6)
    with col3:
        densidade = st.slider("Focos próximos (24h)", 0, 60, 8)
        dist = st.slider("Distância de área protegida (km)", 0.0, 150.0, 20.0)
        mes = st.slider("Mês", 1, 12, 8)

    if st.button("🎯 Classificar risco", type="primary", use_container_width=True):
        foco = {
            "criticidade_base": crit, "temperatura_k": temp, "frp_mw": frp,
            "umidade_pct": umidade, "dias_sem_chuva": dias_seco, "ndvi": ndvi,
            "densidade_focos_24h": densidade, "dist_area_protegida_km": dist,
            "mes": mes, "estacao_seca": 1 if mes in (6, 7, 8, 9, 10) else 0,
            "bioma": bioma, "sensor": sensor,
        }
        r = prever_risco(foco)
        risco = r["grau_risco"]
        st.markdown(
            f"<div style='padding:18px;border-radius:10px;text-align:center;"
            f"background:{CORES_RISCO[risco]};color:white;font-size:26px;"
            f"font-weight:700'>RISCO {risco}</div>",
            unsafe_allow_html=True,
        )
        probs = pd.Series(r["probabilidades"]).reindex(
            ["BAIXO", "MEDIO", "ALTO", "CRITICO"])
        fig = px.bar(probs, color=probs.index, color_discrete_map=CORES_RISCO)
        fig.update_layout(showlegend=False, yaxis_title="Probabilidade",
                          xaxis_title="", yaxis_tickformat=".0%")
        st.plotly_chart(fig, use_container_width=True)
