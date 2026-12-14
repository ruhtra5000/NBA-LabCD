from scipy.stats import pearsonr
import pandas as pd



def calcularSignificancia(df, time, variavel_alvo, variaveis_numericas, alpha=0.05):
    dados = df[df["nome_time"] == time].copy()

    if variavel_alvo not in variaveis_numericas:
        raise ValueError("Variável alvo inválida.")

    resultados = []

    for variavel in variaveis_numericas:
        if variavel == variavel_alvo:
            continue

        # Remove registros com valores ausentes nas duas variáveis
        pares = dados[[variavel_alvo, variavel]].dropna()

        # Verifica se existem observações suficientes e variação
        if (
            len(pares) < 3
            or pares[variavel_alvo].nunique() < 2
            or pares[variavel].nunique() < 2
        ):
            continue

        # Calcula o coeficiente e o p-valor
        coeficiente, p_valor = pearsonr(
            pares[variavel_alvo],
            pares[variavel]
        )

        resultados.append({
            "variavel": variavel,
            "correlacao": coeficiente,
            "p_valor": p_valor,
            "significativa": p_valor < alpha
        })

    resultado = pd.DataFrame(resultados)

    if resultado.empty:
        return resultado

    # Ordena pelo menor p-valor
    resultado = resultado.sort_values(
        by="p_valor",
        ascending=True
    ).reset_index(drop=True)

    return resultado.head(10)
