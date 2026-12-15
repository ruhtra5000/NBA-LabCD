import numpy as np
import pandas as pd


def calcularVif(df: pd.DataFrame, time, variavel_alvo, variaveis_numericas):
    if variavel_alvo not in variaveis_numericas:
        raise ValueError("Variável alvo inválida.")

    dados = df.loc[df["nome_time"] == time, variaveis_numericas].replace(
        [np.inf, -np.inf], np.nan
    )
    # Mantém o alvo para filtrar os jogos em que ele foi observado.
    colunas_validas = dados.columns[dados.nunique() > 1].union([variavel_alvo], sort=False)
    dados = dados[colunas_validas].dropna()
    preditoras = dados.drop(columns=variavel_alvo)
    preditoras = preditoras.loc[:, preditoras.nunique() > 1]

    if preditoras.empty or len(dados) < 3 or len(dados) <= preditoras.shape[1]:
        return pd.Series(dtype=float)

    # Centralizar as colunas equivale a incluir o intercepto em cada regressão.
    valores = preditoras.to_numpy(dtype=float)
    valores = (valores - valores.mean(axis=0)) / valores.std(axis=0)

    fatores = []
    for indice in range(valores.shape[1]):
        preditora = valores[:, indice]
        demais = np.delete(valores, indice, axis=1)
        coeficientes, *_ = np.linalg.lstsq(demais, preditora, rcond=None)
        residuos = preditora - demais @ coeficientes
        fracao_residual = (residuos @ residuos) / (preditora @ preditora)

        if fracao_residual <= np.finfo(float).eps:
            fatores.append(np.inf)
        else:
            fatores.append(max(1.0, 1 / fracao_residual))

    # Os menores fatores indicam menor redundância linear entre preditoras.
    return pd.Series(fatores, index=preditoras.columns).sort_values(kind="stable").head(10)
