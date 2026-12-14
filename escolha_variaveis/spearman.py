import pandas as pd


def calcularSpearman(df: pd.DataFrame, time, variavel_alvo, variaveis_numericas):
    dados = df[df["nome_time"] == time].copy()

    if variavel_alvo not in variaveis_numericas:
        raise ValueError("Variável alvo inválida.")

    correlacoes = (
        dados[variaveis_numericas]
        .corr(method="spearman")[variavel_alvo]
        .drop(labels=[variavel_alvo])
        .dropna()
    )

    correlacoes = correlacoes.reindex(
        correlacoes.abs().sort_values(ascending=False).index
    )

    return correlacoes.head(10)
