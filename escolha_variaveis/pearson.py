import pandas as pd


def calcularPearson(df: pd.DataFrame, time, variavel_alvo, variaveis_numericas):
    # Filtra os registros do time selecionado
    dados = df[df["nome_time"] == time].copy()

    # Verifica se a variável alvo é válida
    if variavel_alvo not in variaveis_numericas:
        raise ValueError("Variável alvo inválida.")

    # Calcula a correlação da variável alvo com as demais
    correlacoes = (
        dados[variaveis_numericas]
        .corr(method="pearson")[variavel_alvo]
        .drop(labels=[variavel_alvo])
        .dropna()
    )

    # Ordena pelo valor absoluto da correlação
    correlacoes = correlacoes.reindex(
        correlacoes.abs().sort_values(ascending=False).index
    )

    # Retorna as TOP 10 variaveis correlatas
    return correlacoes.head(10)


def interpretarCorrelacao(valor):
    intensidade = abs(valor)

    if intensidade < 0.20:
        classificacao = "Muito fraca"
    elif intensidade < 0.40:
        classificacao = "Fraca"
    elif intensidade < 0.60:
        classificacao = "Moderada"
    elif intensidade < 0.80:
        classificacao = "Forte"
    else:
        classificacao = "Muito forte"

    if valor > 0:
        direcao = "positiva"
    elif valor < 0:
        direcao = "negativa"
    else:
        return "Sem correlação linear"

    return f"Correlação {direcao} {classificacao.lower()}"
