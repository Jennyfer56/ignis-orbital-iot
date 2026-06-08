"""
Treinamento do modelo de risco de alastramento - Ignis Orbital (IoT / ML)
==========================================================================

Treina um classificador (Random Forest) que prevê o GRAU DE RISCO de
alastramento de um foco de calor: BAIXO / MEDIO / ALTO / CRITICO.

Demonstra o valor do Machine Learning comparando o modelo treinado contra
uma REGRA SIMPLES (só temperatura) - exatamente o tipo de heurística que o ML
supera. Gera previsões, métricas e visualizações para o dashboard.

Artefatos gerados em modelo/:
  - modelo_risco.joblib        (modelo + metadados das features)
  - metricas.json              (acurácia, F1, comparação com baseline, CV)
  - matriz_confusao.png
  - importancia_features.png
"""

import json
import sys
import os
import joblib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report, confusion_matrix
)

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.tratamento import (
    carregar_dados, tratar, preparar_X, ALVO, CLASSES
)

RANDOM_STATE = 42


def regra_simples(temperatura_k):
    """
    BASELINE: classifica risco só pela temperatura de brilho.
    É a 'regra if/else' que queremos superar com Machine Learning.
    """
    risco = np.empty(len(temperatura_k), dtype=object)
    risco[temperatura_k < 325] = "BAIXO"
    risco[(temperatura_k >= 325) & (temperatura_k < 340)] = "MEDIO"
    risco[(temperatura_k >= 340) & (temperatura_k < 355)] = "ALTO"
    risco[temperatura_k >= 355] = "CRITICO"
    return risco


def treinar():
    print(">> Carregando e tratando os dados...")
    df = tratar(carregar_dados())
    X = preparar_X(df)
    y = df[ALVO]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
    )
    print(f"   Treino: {len(X_train)} | Teste: {len(X_test)}")

    # --- Modelo: Random Forest ---
    print(">> Treinando Random Forest...")
    modelo = RandomForestClassifier(
        n_estimators=300,
        max_depth=14,
        min_samples_leaf=2,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight="balanced",
    )
    modelo.fit(X_train, y_train)

    y_pred = modelo.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="macro")

    # validação cruzada (robustez)
    cv = cross_val_score(modelo, X, y, cv=5, scoring="accuracy", n_jobs=-1)

    # --- Baseline: regra só de temperatura ---
    df_test = df.loc[X_test.index]
    y_base = regra_simples(df_test["temperatura_k"].values)
    acc_base = accuracy_score(y_test, y_base)

    print(f"\n   Acurácia do MODELO (Random Forest): {acc:.3f}")
    print(f"   Acurácia da REGRA simples (baseline): {acc_base:.3f}")
    print(f"   Ganho do ML sobre a regra: +{(acc - acc_base) * 100:.1f} p.p.")
    print(f"   F1 macro: {f1:.3f}")
    print(f"   Acurácia média (CV 5-fold): {cv.mean():.3f} (+/- {cv.std():.3f})")
    print("\n" + classification_report(y_test, y_pred))

    # --- Salva o modelo + metadados ---
    os.makedirs("modelo", exist_ok=True)
    joblib.dump(
        {"modelo": modelo, "colunas": list(X.columns), "classes": CLASSES},
        "modelo/modelo_risco.joblib",
    )

    metricas = {
        "acuracia_modelo": round(float(acc), 4),
        "f1_macro": round(float(f1), 4),
        "acuracia_baseline_regra": round(float(acc_base), 4),
        "ganho_ml_pp": round(float((acc - acc_base) * 100), 2),
        "cv_acuracia_media": round(float(cv.mean()), 4),
        "cv_acuracia_std": round(float(cv.std()), 4),
        "n_treino": int(len(X_train)),
        "n_teste": int(len(X_test)),
        "classes": CLASSES,
        "relatorio": classification_report(
            y_test, y_pred, output_dict=True
        ),
    }
    with open("modelo/metricas.json", "w", encoding="utf-8") as f:
        json.dump(metricas, f, indent=2, ensure_ascii=False)

    # --- Matriz de confusão ---
    cm = confusion_matrix(y_test, y_pred, labels=CLASSES)
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="OrRd",
                xticklabels=CLASSES, yticklabels=CLASSES,
                cbar_kws={"label": "Nº de focos"})
    plt.title("Matriz de Confusão - Risco de Alastramento", fontweight="bold")
    plt.ylabel("Risco real")
    plt.xlabel("Risco previsto pelo modelo")
    plt.tight_layout()
    plt.savefig("modelo/matriz_confusao.png", dpi=130)
    plt.close()

    # --- Importância das features ---
    imp = sorted(zip(X.columns, modelo.feature_importances_),
                 key=lambda t: t[1], reverse=True)[:12]
    nomes = [n for n, _ in imp][::-1]
    vals = [v for _, v in imp][::-1]
    plt.figure(figsize=(8, 6))
    plt.barh(nomes, vals, color="#d7491f")
    plt.title("Variáveis que mais pesam no risco (Random Forest)",
              fontweight="bold")
    plt.xlabel("Importância")
    plt.tight_layout()
    plt.savefig("modelo/importancia_features.png", dpi=130)
    plt.close()

    print("\n>> Artefatos salvos em modelo/: modelo_risco.joblib, metricas.json, "
          "matriz_confusao.png, importancia_features.png")
    return metricas


if __name__ == "__main__":
    treinar()
