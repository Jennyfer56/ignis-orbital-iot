# Arquitetura da Solução — Ignis Orbital (IoT / Machine Learning)

## Visão geral

O componente de IoT/IA é responsável por **classificar o risco de alastramento**
de cada foco de calor detectado por satélite. Ele se sustenta de forma
independente (dados → treino → previsão → dashboard) e, opcionalmente, expõe o
modelo via API para integração com a API .NET do ecossistema Ignis Orbital.

## Fluxo de dados (pipeline de Machine Learning)

```mermaid
flowchart TD
    A[Satélite NASA FIRMS / INPE<br/>sensores MODIS e VIIRS] --> B[Coleta de dados<br/>data/gerar_dados.py ou carregar_firms.py]
    B --> C[Tratamento e engenharia de atributos<br/>src/tratamento.py]
    C --> D[Treinamento do modelo<br/>src/treinar_modelo.py<br/>Random Forest]
    D --> E[(Modelo treinado<br/>modelo/modelo_risco.joblib)]
    D --> F[Métricas e gráficos<br/>matriz de confusão, importância]
    E --> G[Geração de previsões<br/>src/prever.py]
    G --> H[Dashboard analítico<br/>dashboard/app.py - Streamlit]
    G --> I[Serviço de IA - opcional<br/>api/servico_ia.py - FastAPI]
    F --> H
```

## Onde a IA entra no ecossistema do grupo

```mermaid
flowchart LR
    SAT[Telemetria do satélite<br/>temperatura, FRP, coordenadas] --> NET[API .NET<br/>ingestão e validação]
    NET -->|POST /prever| IA[Serviço de IA<br/>IoT / Machine Learning]
    IA -->|grau de risco| NET
    NET --> DB[(Banco Oracle<br/>GS_ALERTAS)]
    DB --> JAVA[API Java<br/>regra de negócio]
    JAVA --> MOBILE[App Mobile<br/>alertas para a população]
```

> **Importante (avaliação):** a entrega de **IoT** é avaliada de forma
> independente — o dashboard, o modelo treinado e as previsões deste
> repositório bastam para cumprir 100% da trilha de Machine Learning. A
> integração com o .NET (seta `POST /prever`) é um **bônus de arquitetura**
> que dá coerência à solução do grupo, mas não é pré-requisito da nota de IoT.

## Componentes

| Camada | Arquivo | Responsabilidade |
|---|---|---|
| Coleta | `data/gerar_dados.py` | Gera dataset realista de focos de calor |
| Coleta (real) | `data/carregar_firms.py` | Baixa focos reais do NASA FIRMS |
| Tratamento | `src/tratamento.py` | Limpeza + engenharia de atributos |
| Treino | `src/treinar_modelo.py` | Treina, avalia e salva o Random Forest |
| Previsão | `src/prever.py` | Classifica novos focos |
| Dashboard | `dashboard/app.py` | Interface analítica (Streamlit) |
| API (opcional) | `api/servico_ia.py` | Expõe o modelo (integra com .NET) |
