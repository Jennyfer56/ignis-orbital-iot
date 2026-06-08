"""
Tratamento e preparação dos dados - Ignis Orbital (IoT / Machine Learning)
===========================================================================

Centraliza a limpeza e a engenharia de atributos usada tanto no treino quanto
na previsão, garantindo que o dado entre SEMPRE no mesmo formato no modelo.
"""

import pandas as pd

# Features numéricas usadas pelo modelo
FEATURES_NUMERICAS = [
    "criticidade_base",
    "temperatura_k",
    "frp_mw",
    "umidade_pct",
    "dias_sem_chuva",
    "ndvi",
    "densidade_focos_24h",
    "dist_area_protegida_km",
    "mes",
    "estacao_seca",
]

# Features categóricas (serão codificadas via one-hot)
FEATURES_CATEGORICAS = ["bioma", "sensor"]

ALVO = "grau_risco"
CLASSES = ["BAIXO", "MEDIO", "ALTO", "CRITICO"]


def carregar_dados(caminho="data/focos_calor.csv"):
    """Lê o CSV de focos de calor."""
    return pd.read_csv(caminho, parse_dates=["data_captura"])


def tratar(df):
    """
    Limpeza + engenharia de atributos.
    - Remove duplicatas e linhas sem alvo.
    - Garante tipos corretos.
    - Trata valores ausentes (mediana para numérico, moda para categórico).
    """
    df = df.copy()
    df = df.drop_duplicates()

    # remove registros sem rótulo (não servem para treino supervisionado)
    if ALVO in df.columns:
        df = df.dropna(subset=[ALVO])

    # imputação simples de ausentes
    for col in FEATURES_NUMERICAS:
        if col in df.columns and df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())
    for col in FEATURES_CATEGORICAS:
        if col in df.columns and df[col].isna().any():
            df[col] = df[col].fillna(df[col].mode().iloc[0])

    return df


def preparar_X(df):
    """
    Monta a matriz de features X com one-hot nas categóricas.
    Retorna um DataFrame pronto para o modelo.
    """
    df = df.copy()
    X = df[FEATURES_NUMERICAS].copy()
    X_cat = pd.get_dummies(df[FEATURES_CATEGORICAS], prefix=FEATURES_CATEGORICAS)
    X = pd.concat([X, X_cat], axis=1)
    return X


if __name__ == "__main__":
    df = tratar(carregar_dados())
    X = preparar_X(df)
    print("Dados tratados:", df.shape)
    print("Matriz de features X:", X.shape)
    print("Colunas de X:", list(X.columns))
