"""
Geração de previsões - Ignis Orbital (IoT / Machine Learning)
==============================================================

Carrega o modelo treinado e classifica o grau de risco de um novo foco de calor.
Usado pelo dashboard e pelo serviço de API (integração com o .NET).
"""

import os
import joblib
import pandas as pd

_CACHE = {}


def carregar_modelo(caminho="modelo/modelo_risco.joblib"):
    if caminho not in _CACHE:
        _CACHE[caminho] = joblib.load(caminho)
    return _CACHE[caminho]


def prever_risco(foco: dict, caminho_modelo="modelo/modelo_risco.joblib"):
    """
    Recebe um dicionário com os atributos de um foco de calor e retorna
    o grau de risco previsto + a probabilidade de cada classe.

    Exemplo de entrada:
        {
            "criticidade_base": 9, "temperatura_k": 358.0, "frp_mw": 120.5,
            "umidade_pct": 30.0, "dias_sem_chuva": 25, "ndvi": 0.7,
            "densidade_focos_24h": 15, "dist_area_protegida_km": 5.0,
            "mes": 8, "estacao_seca": 1, "bioma": "Amazonia", "sensor": "MODIS"
        }
    """
    pacote = carregar_modelo(caminho_modelo)
    modelo, colunas = pacote["modelo"], pacote["colunas"]

    # monta uma linha com one-hot, alinhada às colunas do treino
    linha = {c: 0 for c in colunas}
    for k, v in foco.items():
        if k in linha:                      # feature numérica
            linha[k] = v
        else:                               # feature categórica -> one-hot
            chave = f"{k}_{v}"
            if chave in linha:
                linha[chave] = 1

    X = pd.DataFrame([linha])[colunas]
    classe = modelo.predict(X)[0]
    probs = dict(zip(modelo.classes_, modelo.predict_proba(X)[0].round(3)))
    return {"grau_risco": classe, "probabilidades": probs}


if __name__ == "__main__":
    exemplo = {
        "criticidade_base": 9, "temperatura_k": 360.0, "frp_mw": 150.0,
        "umidade_pct": 25.0, "dias_sem_chuva": 30, "ndvi": 0.75,
        "densidade_focos_24h": 20, "dist_area_protegida_km": 3.0,
        "mes": 9, "estacao_seca": 1, "bioma": "Amazonia", "sensor": "MODIS",
    }
    print("Foco de teste (Amazônia, quente, seco):")
    print(prever_risco(exemplo))
