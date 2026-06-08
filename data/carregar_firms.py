"""
Carregador de dados REAIS do NASA FIRMS - Ignis Orbital (IoT / ML)
===================================================================

O projeto roda por padrão com dados sintéticos (data/gerar_dados.py) para ser
reprodutível. Este módulo permite trocar por dados REAIS de focos de calor do
NASA FIRMS, dando ainda mais credibilidade à entrega.

Como obter sua chave (gratuita):
    1. Acesse https://firms.modaps.eosdis.nasa.gov/api/map_key/
    2. Cadastre seu e-mail e receba sua MAP_KEY.

Como usar:
    python data/carregar_firms.py SUA_MAP_KEY

A API de área retorna CSV de focos por bounding box. Exemplo (Brasil/Am. do Sul):
    https://firms.modaps.eosdis.nasa.gov/api/area/csv/{MAP_KEY}/VIIRS_NOAA20_NRT/-74,-34,-34,6/2

Campos reais retornados pelo FIRMS incluem: latitude, longitude, bright_ti4
(temperatura de brilho), frp (Fire Radiative Power), acq_date, satellite, etc.

Obs.: requer conexão de internet liberada para firms.modaps.eosdis.nasa.gov.
"""

import sys
import pandas as pd

# Bounding box aproximado do Brasil: oeste,sul,leste,norte
BBOX_BRASIL = "-74,-34,-34,6"
FONTE = "VIIRS_NOAA20_NRT"   # sensor VIIRS, near real-time


def baixar_focos_firms(map_key: str, dias: int = 2) -> pd.DataFrame:
    url = (f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/"
           f"{map_key}/{FONTE}/{BBOX_BRASIL}/{dias}")
    print(f">> Baixando focos reais do NASA FIRMS ({dias} dia(s))...")
    df = pd.read_csv(url)
    print(f"   {len(df)} focos reais recebidos.")
    return df


def mapear_para_schema(df_firms: pd.DataFrame) -> pd.DataFrame:
    """
    Converte o CSV do FIRMS para o schema usado pelo modelo. As variáveis
    ambientais (umidade, dias_sem_chuva, ndvi, criticidade do bioma) precisam
    ser enriquecidas por outras fontes; aqui ficam como placeholder para você
    cruzar com dados de bioma/clima da região.
    """
    col_temp = "bright_ti4" if "bright_ti4" in df_firms.columns else "brightness"
    out = pd.DataFrame({
        "latitude": df_firms["latitude"],
        "longitude": df_firms["longitude"],
        "temperatura_k": df_firms[col_temp],
        "frp_mw": df_firms.get("frp", 0),
        "satelite": df_firms.get("satellite", "FIRMS"),
        "data_captura": df_firms.get("acq_date"),
    })
    return out


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Uso: python data/carregar_firms.py SUA_MAP_KEY")
        sys.exit(1)
    bruto = baixar_focos_firms(sys.argv[1])
    tratado = mapear_para_schema(bruto)
    tratado.to_csv("data/focos_firms_reais.csv", index=False)
    print(">> Salvo em data/focos_firms_reais.csv")
    print(tratado.head())
