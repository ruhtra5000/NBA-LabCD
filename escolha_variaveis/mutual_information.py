import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression


def calcularInformacaoMutua(df: pd.DataFrame, time, variavel_alvo, variaveis_numericas):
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

    if preditoras.empty or len(dados) < 4 or alvo.nunique() < 2:
        return pd.Series(dtype=float)

    estimar = mutual_info_classif if variavel_alvo == "resultado" else mutual_info_regression
    informacoes = estimar(
        preditoras,
        alvo,
        discrete_features=preditoras.columns == "resultado",
        n_neighbors=3,
        random_state=42,
    )

    resultado = pd.Series(informacoes, index=preditoras.columns)
    return resultado.sort_values(ascending=False, kind="stable").head(10)
