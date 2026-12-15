import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor


def calcularImportanciaRandomForest(df: pd.DataFrame, time, variavel_alvo, variaveis_numericas):
    if variavel_alvo not in variaveis_numericas:
        raise ValueError("Variável alvo inválida.")

    dados = df.loc[df["nome_time"] == time, variaveis_numericas].replace(
        [np.inf, -np.inf], np.nan
    )
    colunas_validas = dados.columns[dados.nunique() > 1].union([variavel_alvo], sort=False)
    dados = dados[colunas_validas].dropna()
    preditoras = dados.drop(columns=variavel_alvo)
    preditoras = preditoras.loc[:, preditoras.nunique() > 1]
    alvo = dados[variavel_alvo]

    if preditoras.empty or len(dados) < 6 or alvo.nunique() < 2:
        return pd.DataFrame(columns=["importancia", "acima_media"])

    floresta = RandomForestClassifier if variavel_alvo == "resultado" else RandomForestRegressor
    modelo = floresta(
        n_estimators=100,
        max_features="sqrt",
        min_samples_leaf=3,
        random_state=42,
    )
    modelo.fit(preditoras, alvo)

    importancias = pd.Series(modelo.feature_importances_, index=preditoras.columns)
    resultado = pd.DataFrame({
        "importancia": importancias,
        "acima_media": importancias > importancias.mean(),
    })
    return resultado.sort_values("importancia", ascending=False, kind="stable").head(10)
