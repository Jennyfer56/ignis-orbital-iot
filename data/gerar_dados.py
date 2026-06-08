"""
Gerador de dados de focos de calor - Projeto Ignis Orbital (IoT / Machine Learning)
====================================================================================

Gera um dataset SINTÉTICO porém REALISTA de focos de calor detectados por satélite,
espelhando a estrutura dos dados públicos do NASA FIRMS (sensores MODIS/VIIRS) e do
programa Queimadas do INPE.

Por que sintético? Para o projeto ser 100% reprodutível (qualquer pessoa roda e obtém
o mesmo resultado) sem depender de chave de API ou de existir fogo ativo no momento.
As relações entre as variáveis foram desenhadas com base no comportamento real de
focos de calor, de modo que o modelo de Machine Learning aprenda um padrão legítimo.

Para usar DADOS REAIS do NASA FIRMS, veja data/carregar_firms.py.

Saída: data/focos_calor.csv
"""

import numpy as np
import pandas as pd

RANDOM_STATE = 42
rng = np.random.default_rng(RANDOM_STATE)

N = 5000  # número de focos de calor

# ---------------------------------------------------------------------------
# 1. Biomas brasileiros e sua criticidade base (peso para o risco)
#    Quanto mais inflamável/sensível o bioma, maior a criticidade.
# ---------------------------------------------------------------------------
BIOMAS = {
    # nome           criticidade  bbox aproximado (lat_min, lat_max, lon_min, lon_max)
    "Amazonia":      (9, (-9.0,  2.0,  -70.0, -50.0)),
    "Cerrado":       (7, (-20.0, -5.0, -55.0, -45.0)),
    "Pantanal":      (8, (-21.0, -16.0, -58.0, -55.0)),
    "MataAtlantica": (8, (-28.0, -15.0, -50.0, -40.0)),
    "Caatinga":      (6, (-15.0, -5.0,  -43.0, -37.0)),
    "Pampa":         (5, (-33.0, -28.0, -57.0, -52.0)),
}

SATELITES = {
    # nome        sensor
    "Aqua":     "MODIS",
    "Terra":    "MODIS",
    "NOAA-20":  "VIIRS",
    "Suomi-NPP": "VIIRS",
}

nomes_bioma = list(BIOMAS.keys())
prob_bioma = np.array([0.34, 0.25, 0.10, 0.16, 0.10, 0.05])  # Amazônia/Cerrado dominam

bioma_escolhido = rng.choice(nomes_bioma, size=N, p=prob_bioma)
sat_escolhido = rng.choice(list(SATELITES.keys()), size=N)

# ---------------------------------------------------------------------------
# 2. Geração das features (com distribuições realistas)
# ---------------------------------------------------------------------------
criticidade = np.array([BIOMAS[b][0] for b in bioma_escolhido], dtype=float)

# Coordenadas dentro do bbox de cada bioma
lat = np.empty(N)
lon = np.empty(N)
for i, b in enumerate(bioma_escolhido):
    _, (la0, la1, lo0, lo1) = BIOMAS[b]
    lat[i] = rng.uniform(la0, la1)
    lon[i] = rng.uniform(lo0, lo1)

# Temperatura de brilho (K) - FIRMS reporta "brightness"; fogo ativo ~ 300-420 K
temperatura_k = rng.normal(335, 22, N).clip(300, 420)

# FRP - Fire Radiative Power (MW) - distribuição assimétrica (lognormal)
frp = rng.lognormal(mean=2.3, sigma=0.9, size=N).clip(0.3, 350)

# Umidade relativa (%) - menor umidade favorece alastramento
umidade = rng.normal(55, 18, N).clip(8, 98)

# Dias sem chuva (proxy de seca/estiagem)
dias_sem_chuva = rng.poisson(12, N).clip(0, 60)

# NDVI (índice de vegetação 0-1) - mais vegetação = mais combustível
ndvi = rng.beta(2.5, 2.0, N).clip(0.05, 0.95)

# Densidade de focos num raio de 24h (quantos focos próximos recentes)
densidade_focos_24h = rng.poisson(6, N).clip(0, 60)

# Distância até a área de preservação mais próxima (km) - perto = mais crítico
dist_area_protegida_km = rng.exponential(25, N).clip(0, 150)

# Mês (sazonalidade - seca brasileira concentra queimadas entre jun-out)
mes = rng.choice(range(1, 13), size=N,
                 p=np.array([3,3,4,4,6,11,15,17,14,10,7,6]) / 100)

def estacao_seca(m):
    return 1 if m in (6, 7, 8, 9, 10) else 0
estacao_seca_flag = np.array([estacao_seca(m) for m in mes])

# ---------------------------------------------------------------------------
# 3. Geração do ALVO: Grau de Risco de Alastramento
#    Combinação ponderada das features + ruído -> score latente -> 4 classes.
#    O ruído garante que o problema NÃO seja trivial (uma regra simples não basta),
#    forçando o modelo de ML a aprender as interações.
# ---------------------------------------------------------------------------
def norm(x):
    return (x - x.min()) / (x.max() - x.min() + 1e-9)

score = (
    0.28 * norm(temperatura_k) +
    0.24 * norm(frp) +
    0.14 * (criticidade / 10.0) +
    0.12 * norm(dias_sem_chuva) +
    0.08 * norm(100 - umidade) +
    0.06 * norm(densidade_focos_24h) +
    0.05 * norm(ndvi) +
    0.03 * norm(150 - dist_area_protegida_km) +
    0.05 * estacao_seca_flag
)
# ruído gaussiano para tornar o problema realista (não 100% separável),
# porém calibrado para que o sinal das variáveis ainda domine.
score = score + rng.normal(0, 0.015, N)

# Discretiza em 4 classes por quantis -> distribuição equilibrada
limites = np.quantile(score, [0.25, 0.55, 0.82])
def classificar(s):
    if s < limites[0]:
        return "BAIXO"
    elif s < limites[1]:
        return "MEDIO"
    elif s < limites[2]:
        return "ALTO"
    return "CRITICO"
grau_risco = np.array([classificar(s) for s in score])

# ---------------------------------------------------------------------------
# 4. Monta o DataFrame final
# ---------------------------------------------------------------------------
df = pd.DataFrame({
    "id_foco": np.arange(1, N + 1),
    "data_captura": pd.to_datetime("2025-01-01") +
                    pd.to_timedelta(rng.integers(0, 365, N), unit="D"),
    "satelite": sat_escolhido,
    "sensor": [SATELITES[s] for s in sat_escolhido],
    "bioma": bioma_escolhido,
    "criticidade_base": criticidade.astype(int),
    "latitude": lat.round(4),
    "longitude": lon.round(4),
    "temperatura_k": temperatura_k.round(2),
    "frp_mw": frp.round(2),
    "umidade_pct": umidade.round(1),
    "dias_sem_chuva": dias_sem_chuva,
    "ndvi": ndvi.round(3),
    "densidade_focos_24h": densidade_focos_24h,
    "dist_area_protegida_km": dist_area_protegida_km.round(1),
    "mes": mes,
    "estacao_seca": estacao_seca_flag,
    "grau_risco": grau_risco,
})

if __name__ == "__main__":
    df.to_csv("data/focos_calor.csv", index=False)
    print(f"Dataset gerado: {len(df)} focos de calor -> data/focos_calor.csv")
    print("\nDistribuicao do grau de risco:")
    print(df["grau_risco"].value_counts())
    print("\nPrimeiras linhas:")
    print(df.head())
