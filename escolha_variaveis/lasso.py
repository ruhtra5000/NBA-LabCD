import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Lasso
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def calcularLasso(df: pd.DataFrame, time, variavel_alvo, variaveis_numericas):
    if variavel_alvo not in variaveis_numericas:
        raise ValueError("Variável alvo inválida.")

    dados = df.loc[df["nome_time"] == time]
    if "data_partida" in dados:
        dados = dados.sort_values("data_partida", kind="stable")

    dados = dados[variaveis_numericas].replace([np.inf, -np.inf], np.nan)
    colunas_validas = dados.columns[dados.nunique() > 1].union([variavel_alvo], sort=False)
    dados = dados[colunas_validas].dropna()
    preditoras = dados.drop(columns=variavel_alvo)
    preditoras = preditoras.loc[:, preditoras.nunique() > 1]
    alvo = dados[variavel_alvo]

    if preditoras.empty or len(dados) < 6 or alvo.nunique() < 2:
        return pd.Series(dtype=float)

    valores = preditoras.to_numpy(dtype=float)
    alvo = alvo.to_numpy(dtype=float)
    separador = TimeSeriesSplit(n_splits=5, test_size=max(1, len(dados) // 10))
    divisoes = [
        (treino, validacao)
        for treino, validacao in separador.split(valores)
        if alvo[treino].min() < alvo[treino].max()
    ]

    # Ajusta a padronização das preditoras e do alvo em cada conjunto de treino.
    modelo = TransformedTargetRegressor(
        regressor=make_pipeline(StandardScaler(), Lasso(alpha=1.0, max_iter=100000)),
        transformer=StandardScaler(),
    )
    if divisoes:
        busca = GridSearchCV(
            modelo,
            {"regressor__lasso__alpha": np.geomspace(1.0, 0.003, num=21)},
            scoring="neg_mean_squared_error",
            cv=divisoes,
        )
        busca.fit(valores, alvo)
        modelo = busca.best_estimator_
    else:
        modelo.fit(valores, alvo)

    coeficientes = pd.Series(
        modelo.regressor_.named_steps["lasso"].coef_, index=preditoras.columns
    )
    ordem = coeficientes.abs().sort_values(ascending=False, kind="stable").index
    return coeficientes.reindex(ordem).head(10)
