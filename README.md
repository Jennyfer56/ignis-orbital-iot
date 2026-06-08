# Ignis Orbital — Monitoramento Orbital de Queimadas

### Global Solution 2026/1 · Disciplina: *Disruptive Architectures: IoT, IoB & Generative IA*
**Trilha escolhida:** Machine Learning · **Tema:** Space Connect

---

## O problema

O monitoramento de queimadas no Brasil é essencialmente **espacial**: satélites de
órbita polar (sensores MODIS e VIIRS) detectam a radiação térmica da superfície e
geram milhares de "focos de calor" por dia. Saber *onde há fogo* não basta — o que
salva floresta e vidas é saber **quais focos têm maior risco de se alastrar**, para
priorizar o combate.

**Ignis Orbital** usa Machine Learning para classificar cada foco de calor em quatro
graus de risco de alastramento — **BAIXO, MÉDIO, ALTO, CRÍTICO** — cruzando a
intensidade térmica do satélite com o contexto da região (bioma, seca, vegetação,
proximidade de áreas protegidas e densidade de focos vizinhos).

## Por que Machine Learning (e não uma regra)?

Uma regra simples ("se a temperatura passar de X, risco alto") ignora que o risco
real depende da **combinação** de várias variáveis. O projeto comprova isso na
prática: o modelo treinado supera em **mais de 20 pontos percentuais** uma regra
baseada apenas na temperatura. Os números exatos ficam em `modelo/metricas.json` e
aparecem no dashboard.

---

## Estrutura do projeto

```
ignis-orbital-iot/
├── data/
│   ├── gerar_dados.py        # gera o dataset (focos de calor realistas)
│   ├── focos_calor.csv        # dataset gerado
│   └── carregar_firms.py      # baixa dados REAIS do NASA FIRMS (opcional)
├── src/
│   ├── tratamento.py          # limpeza + engenharia de atributos
│   ├── treinar_modelo.py      # treino, avaliação e exportação do modelo
│   └── prever.py              # classifica novos focos
├── modelo/
│   ├── modelo_risco.joblib    # modelo treinado
│   ├── metricas.json          # métricas de avaliação
│   ├── matriz_confusao.png
│   └── importancia_features.png
├── dashboard/
│   └── app.py                 # dashboard analítico (Streamlit)
├── api/
│   └── servico_ia.py          # API que expõe o modelo (integra com o .NET)
├── docs/
│   └── arquitetura.md         # diagramas da arquitetura
└── requirements.txt
```

---

## ▶Como executar

**1. Instalar dependências** (Python 3.10+):
```bash
pip install -r requirements.txt
```

**2. Gerar os dados:**
```bash
python data/gerar_dados.py
```

**3. Treinar o modelo** (gera métricas e gráficos em `modelo/`):
```bash
python src/treinar_modelo.py
```

**4. Abrir o dashboard:**
```bash
streamlit run dashboard/app.py
```

**5. (Opcional) Subir a API de IA:**
```bash
uvicorn api.servico_ia:app --reload --port 8001
# documentação interativa em http://localhost:8001/docs
```

### Usar dados reais do NASA FIRMS (opcional)
Pegue uma chave gratuita em https://firms.modaps.eosdis.nasa.gov/api/map_key/ e rode:
```bash
python data/carregar_firms.py SUA_MAP_KEY
```

---

## O modelo

- **Algoritmo:** Random Forest (`scikit-learn`), com `class_weight="balanced"`.
- **Atributos (features):** temperatura de brilho, FRP (intensidade), criticidade do
  bioma, umidade, dias sem chuva, NDVI (vegetação), densidade de focos em 24h,
  distância de área protegida, mês e estação seca, além do bioma e do sensor.
- **Alvo:** grau de risco (BAIXO / MÉDIO / ALTO / CRÍTICO).
- **Validação:** divisão treino/teste estratificada + validação cruzada 5-fold.
- **Comparação:** baseline de regra simples (só temperatura) para evidenciar o ganho.

---

## Atendimento aos requisitos da disciplina

| Requisito (trilha Machine Learning) | Onde está |
|---|---|
| Coleta e tratamento de dados | `data/gerar_dados.py`, `data/carregar_firms.py`, `src/tratamento.py` |
| Treinamento de modelo | `src/treinar_modelo.py` (Random Forest + validação cruzada) |
| Geração de previsões | `src/prever.py` e a aba "Prever Risco" do dashboard |
| Visualização em dashboard / interface analítica | `dashboard/app.py` (Streamlit) |
| Documentação e diagramas de arquitetura | este README + `docs/arquitetura.md` |
| Instruções de execução | seção "Como executar" |
| Integração com demais disciplinas (software, dados, API, dashboards) | `api/servico_ia.py` conecta ao .NET; alimenta banco Oracle → Java → Mobile |

---

## Equipe — Squad Ignis Orbital

| Integrantes | RM 

| Jennyfer Lee | _preencher_ 
| Leticia Prado | _preencher_ 
| Ivanildo Filho | _preencher_ 
| Paulo Neto | _preencher_ 

> Vídeo de demonstração (até 3 min): _link do YouTube (não listado) aqui_
