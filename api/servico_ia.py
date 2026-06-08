"""
Serviço de IA - Ignis Orbital (IoT / Machine Learning)
=======================================================

Expõe o modelo treinado como uma API HTTP. OPCIONAL para a entrega de IoT
(o requisito da disciplina é o dashboard), mas é a "costura" de integração
com a API .NET: na arquitetura do grupo, o .NET recebe a telemetria do
satélite e chama ESTE endpoint para obter o grau de risco antes de salvar.

Execução:
    uvicorn api.servico_ia:app --reload --port 8001

Teste:
    POST http://localhost:8001/prever
    { "criticidade_base": 9, "temperatura_k": 358, "frp_mw": 120,
      "umidade_pct": 30, "dias_sem_chuva": 25, "ndvi": 0.7,
      "densidade_focos_24h": 15, "dist_area_protegida_km": 5,
      "mes": 8, "estacao_seca": 1, "bioma": "Amazonia", "sensor": "MODIS" }
"""

import os
import sys
from fastapi import FastAPI
from pydantic import BaseModel

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.prever import prever_risco

app = FastAPI(title="Ignis Orbital - Serviço de IA",
              description="Classifica o risco de alastramento de focos de calor.",
              version="1.0")


class Foco(BaseModel):
    criticidade_base: int
    temperatura_k: float
    frp_mw: float
    umidade_pct: float
    dias_sem_chuva: int
    ndvi: float
    densidade_focos_24h: int
    dist_area_protegida_km: float
    mes: int
    estacao_seca: int
    bioma: str
    sensor: str


@app.get("/health")
def health():
    return {"status": "Healthy", "modelo": "carregado"}


@app.post("/prever")
def prever(foco: Foco):
    return prever_risco(foco.model_dump())
