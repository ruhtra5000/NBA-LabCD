import math
import numpy as np
import pandas as pd
import plotly.graph_objects as go


def _graficoVazio(titulo: str):
    fig = go.Figure()
    fig.add_annotation(
        text="Dados insuficientes para gerar o gráfico com esta configuração.",
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=14, color="#64748B"),
    )
    fig.update_layout(
        title=titulo,
        template="plotly_white",
        height=320,
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
    )
    return fig


def graficoCorrelacao(resultados: pd.Series, metodo: str, time: str, variavel_alvo: str):
    titulo = f"Top 10 — Correlação de {metodo} com '{variavel_alvo}' ({time})"
    if resultados is None or resultados.empty:
        return _graficoVazio(titulo)

    serie = resultados.iloc[::-1]
    cores = ["#2563EB" if v >= 0 else "#DC2626" for v in serie.values]
    simbolo = "r" if metodo == "Pearson" else "ρ"

    fig = go.Figure()
    # Traços separados para exibir legenda clara (Positiva vs. Negativa)
    pos = serie[serie >= 0]
    neg = serie[serie < 0]

    if not pos.empty:
        fig.add_trace(
            go.Bar(
                y=pos.index.tolist(),
                x=pos.values.tolist(),
                orientation="h",
                name="Relação Positiva",
                marker_color="#2563EB",
                text=[f"{v:.4f}" for v in pos.values],
                textposition="outside",
                hovertemplate=f"<b>%{{y}}</b><br>{simbolo} = %{{x:.4f}} (adimensional)<extra></extra>",
            )
        )

    if not neg.empty:
        fig.add_trace(
            go.Bar(
                y=neg.index.tolist(),
                x=neg.values.tolist(),
                orientation="h",
                name="Relação Negativa",
                marker_color="#DC2626",
                text=[f"{v:.4f}" for v in neg.values],
                textposition="outside",
                hovertemplate=f"<b>%{{y}}</b><br>{simbolo} = %{{x:.4f}} (adimensional)<extra></extra>",
            )
        )

    fig.add_vline(x=0, line_width=1.5, line_color="#475569")
    fig.update_layout(
        title=titulo,
        xaxis_title=f"Coeficiente de {metodo} ({simbolo}, adimensional)",
        yaxis_title="Variável Independente",
        yaxis=dict(categoryorder="array", categoryarray=serie.index.tolist()),
        xaxis=dict(range=[-1.18, 1.18]),
        template="plotly_white",
        legend_title="Direção da Relação",
        height=460,
        margin=dict(l=210, r=40, t=60, b=50),
    )
    return fig


def graficoSignificancia(resultados: pd.DataFrame, time: str, variavel_alvo: str, alpha: float = 0.05):
    titulo = f"Top 10 — Evidência Estatística (−log₁₀ p-valor) para '{variavel_alvo}' ({time})"
    if resultados is None or resultados.empty:
        return _graficoVazio(titulo)

    df_plot = resultados.iloc[::-1].copy()
    p_clip = df_plot["p_valor"].clip(lower=1e-16)
    df_plot["evidencia"] = -np.log10(p_clip)
    limiar = -math.log10(alpha)

    sig = df_plot[df_plot["significativa"]]
    nao_sig = df_plot[~df_plot["significativa"]]

    fig = go.Figure()
    if not sig.empty:
        fig.add_trace(
            go.Bar(
                y=sig["variavel"].tolist(),
                x=sig["evidencia"].tolist(),
                orientation="h",
                name=f"Significativa (p < {alpha:.2f})",
                marker_color="#16A34A",
                text=[f"p={p:.4f}" if p >= 0.0001 else "p<0.0001" for p in sig["p_valor"]],
                textposition="outside",
                customdata=np.stack([sig["p_valor"], sig["correlacao"]], axis=-1),
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    "−log₁₀(p): %{x:.4f}<br>"
                    "p-valor: %{customdata[0]:.6f}<br>"
                    "r de Pearson: %{customdata[1]:.4f}<extra></extra>"
                ),
            )
        )

    if not nao_sig.empty:
        fig.add_trace(
            go.Bar(
                y=nao_sig["variavel"].tolist(),
                x=nao_sig["evidencia"].tolist(),
                orientation="h",
                name=f"Não significativa (p ≥ {alpha:.2f})",
                marker_color="#94A3B8",
                text=[f"p={p:.4f}" for p in nao_sig["p_valor"]],
                textposition="outside",
                customdata=np.stack([nao_sig["p_valor"], nao_sig["correlacao"]], axis=-1),
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    "−log₁₀(p): %{x:.4f}<br>"
                    "p-valor: %{customdata[0]:.6f}<br>"
                    "r de Pearson: %{customdata[1]:.4f}<extra></extra>"
                ),
            )
        )

    fig.add_vline(
        x=limiar,
        line_width=2,
        line_dash="dash",
        line_color="#DC2626",
        annotation_text=f"Limiar α = {alpha:.2f} ({limiar:.2f})",
        annotation_position="top right",
    )

    max_x = max(float(df_plot["evidencia"].max()), limiar) * 1.25
    fig.update_layout(
        title=titulo,
        xaxis_title="Evidência Estatística: −log₁₀(p-valor) (quanto maior, menor o p-valor)",
        yaxis_title="Variável Independente",
        yaxis=dict(categoryorder="array", categoryarray=df_plot["variavel"].tolist()),
        xaxis=dict(range=[0, max_x]),
        template="plotly_white",
        legend_title="Significância (α = 0,05)",
        height=460,
        margin=dict(l=210, r=60, t=60, b=50),
    )
    return fig


def graficoVif(resultados: pd.Series, time: str, variavel_alvo: str):
    titulo = f"Top 10 Menores VIF — Multicolinearidade para '{variavel_alvo}' ({time})"
    if resultados is None or resultados.empty:
        return _graficoVazio(titulo)

    serie = resultados.iloc[::-1]
    finitos = serie[np.isfinite(serie)]
    teto_inf = max(float(finitos.max()) * 1.3, 15.0) if not finitos.empty else 15.0

    categorias = [
        ("Baixa (VIF < 5)", "#16A34A", lambda v: np.isfinite(v) and v < 5),
        ("Moderada (5 ≤ VIF < 10)", "#D97706", lambda v: np.isfinite(v) and 5 <= v < 10),
        ("Elevada (VIF ≥ 10)", "#DC2626", lambda v: np.isfinite(v) and v >= 10),
        ("Dependência Perfeita (∞)", "#7F1D1D", lambda v: not np.isfinite(v)),
    ]

    fig = go.Figure()
    for nome_cat, cor, condicao in categorias:
        sub = serie[[condicao(v) for v in serie.values]]
        if sub.empty:
            continue
        x_vals = [float(v) if np.isfinite(v) else teto_inf for v in sub.values]
        textos = [f"{v:.4f}" if np.isfinite(v) else "∞" for v in sub.values]
        fig.add_trace(
            go.Bar(
                y=sub.index.tolist(),
                x=x_vals,
                orientation="h",
                name=nome_cat,
                marker_color=cor,
                text=textos,
                textposition="outside",
                hovertemplate="<b>%{y}</b><br>VIF: %{text} (adimensional)<extra></extra>",
            )
        )

    fig.add_vline(
        x=5.0,
        line_width=1.5,
        line_dash="dot",
        line_color="#D97706",
        annotation_text="VIF = 5",
        annotation_position="top right",
    )
    fig.add_vline(
        x=10.0,
        line_width=1.5,
        line_dash="dash",
        line_color="#DC2626",
        annotation_text="VIF = 10",
        annotation_position="top right",
    )

    max_x = max(teto_inf, 12.0) * 1.18
    fig.update_layout(
        title=titulo,
        xaxis_title="Fator de Inflação da Variância — VIF (adimensional)",
        yaxis_title="Variável Independente",
        yaxis=dict(categoryorder="array", categoryarray=serie.index.tolist()),
        xaxis=dict(range=[0, max_x]),
        template="plotly_white",
        legend_title="Nível de Multicolinearidade",
        height=460,
        margin=dict(l=210, r=40, t=60, b=50),
    )
    return fig


def graficoMutualInformation(resultados: pd.Series, time: str, variavel_alvo: str):
    titulo = f"Top 10 — Informação Mútua (MI) com '{variavel_alvo}' ({time})"
    if resultados is None or resultados.empty:
        return _graficoVazio(titulo)

    serie = resultados.iloc[::-1]
    pos = serie[serie > 0]
    nula = serie[serie <= 0]

    fig = go.Figure()
    if not pos.empty:
        fig.add_trace(
            go.Bar(
                y=pos.index.tolist(),
                x=pos.values.tolist(),
                orientation="h",
                name="Dependência Estimada (MI > 0)",
                marker_color="#4F46E5",
                text=[f"{v:.4f}" for v in pos.values],
                textposition="outside",
                hovertemplate="<b>%{y}</b><br>MI: %{x:.4f} nats<extra></extra>",
            )
        )
    if not nula.empty:
        fig.add_trace(
            go.Bar(
                y=nula.index.tolist(),
                x=nula.values.tolist(),
                orientation="h",
                name="Estimativa Nula (MI = 0)",
                marker_color="#94A3B8",
                text=[f"{v:.4f}" for v in nula.values],
                textposition="outside",
                hovertemplate="<b>%{y}</b><br>MI: %{x:.4f} nats<extra></extra>",
            )
        )

    max_x = max(float(serie.max()), 0.1) * 1.25
    fig.update_layout(
        title=titulo,
        xaxis_title="Informação Mútua Estimada (nats)",
        yaxis_title="Variável Independente",
        yaxis=dict(categoryorder="array", categoryarray=serie.index.tolist()),
        xaxis=dict(range=[0, max_x]),
        template="plotly_white",
        legend_title="Classificação",
        height=460,
        margin=dict(l=210, r=40, t=60, b=50),
    )
    return fig


def graficoRandomForest(resultados: pd.DataFrame, time: str, variavel_alvo: str):
    titulo = f"Top 10 — Random Forest Feature Importance para '{variavel_alvo}' ({time})"
    if resultados is None or resultados.empty:
        return _graficoVazio(titulo)

    df_plot = resultados.iloc[::-1]
    acima = df_plot[df_plot["acima_media"]]
    abaixo = df_plot[~df_plot["acima_media"]]

    fig = go.Figure()
    if not acima.empty:
        fig.add_trace(
            go.Bar(
                y=acima.index.tolist(),
                x=acima["importancia"].tolist(),
                orientation="h",
                name="Acima da média",
                marker_color="#0D9488",
                text=[f"{v:.4f}" for v in acima["importancia"]],
                textposition="outside",
                hovertemplate="<b>%{y}</b><br>Importância: %{x:.4f} (proporção)<extra></extra>",
            )
        )
    if not abaixo.empty:
        fig.add_trace(
            go.Bar(
                y=abaixo.index.tolist(),
                x=abaixo["importancia"].tolist(),
                orientation="h",
                name="Na média ou abaixo",
                marker_color="#94A3B8",
                text=[f"{v:.4f}" for v in abaixo["importancia"]],
                textposition="outside",
                hovertemplate="<b>%{y}</b><br>Importância: %{x:.4f} (proporção)<extra></extra>",
            )
        )

    max_x = max(float(df_plot["importancia"].max()), 0.05) * 1.25
    fig.update_layout(
        title=titulo,
        xaxis_title="Importância Relativa (redução normalizada de impureza)",
        yaxis_title="Variável Independente",
        yaxis=dict(categoryorder="array", categoryarray=df_plot.index.tolist()),
        xaxis=dict(range=[0, max_x]),
        template="plotly_white",
        legend_title="Comparação com a Média",
        height=460,
        margin=dict(l=210, r=40, t=60, b=50),
    )
    return fig


def graficoLasso(resultados: pd.Series, time: str, variavel_alvo: str):
    titulo = f"Top 10 — Coeficientes Padronizados LASSO para '{variavel_alvo}' ({time})"
    if resultados is None or resultados.empty:
        return _graficoVazio(titulo)

    serie = resultados.iloc[::-1]
    pos = serie[serie > 0]
    neg = serie[serie < 0]
    zero = serie[serie == 0]

    fig = go.Figure()
    if not pos.empty:
        fig.add_trace(
            go.Bar(
                y=pos.index.tolist(),
                x=pos.values.tolist(),
                orientation="h",
                name="Associação Positiva (β > 0)",
                marker_color="#2563EB",
                text=[f"{v:.4f}" for v in pos.values],
                textposition="outside",
                hovertemplate="<b>%{y}</b><br>β padronizado: %{x:.4f} (desvios-padrão)<extra></extra>",
            )
        )
    if not neg.empty:
        fig.add_trace(
            go.Bar(
                y=neg.index.tolist(),
                x=neg.values.tolist(),
                orientation="h",
                name="Associação Negativa (β < 0)",
                marker_color="#DC2626",
                text=[f"{v:.4f}" for v in neg.values],
                textposition="outside",
                hovertemplate="<b>%{y}</b><br>β padronizado: %{x:.4f} (desvios-padrão)<extra></extra>",
            )
        )
    if not zero.empty:
        fig.add_trace(
            go.Bar(
                y=zero.index.tolist(),
                x=zero.values.tolist(),
                orientation="h",
                name="Coeficiente Zerado (β = 0)",
                marker_color="#94A3B8",
                text=["0.0000" for _ in zero.values],
                textposition="outside",
                hovertemplate="<b>%{y}</b><br>β padronizado: 0.0000 (zerado pela penalização L1)<extra></extra>",
            )
        )

    fig.add_vline(x=0, line_width=1.5, line_color="#475569")
    lim = max(float(serie.abs().max()), 0.1) * 1.28
    fig.update_layout(
        title=titulo,
        xaxis_title="Coeficiente Padronizado β (desvios-padrão do alvo por desvio-padrão da preditora)",
        yaxis_title="Variável Independente",
        yaxis=dict(categoryorder="array", categoryarray=serie.index.tolist()),
        xaxis=dict(range=[-lim, lim]),
        template="plotly_white",
        legend_title="Efeito LASSO (L1)",
        height=460,
        margin=dict(l=210, r=40, t=60, b=50),
    )
    return fig


def graficoRankingHibrido(tabela_hibrida: list, metodos_nomes: dict, metodos_selecionados: list, time: str, variavel_alvo: str):
    titulo = f"Comparação de Posições no Ranking Híbrido — '{variavel_alvo}' ({time})"
    if not tabela_hibrida:
        return _graficoVazio(titulo)

    # Top 10 em ordem inversa para o 1º ficar no topo
    top10 = list(reversed(tabela_hibrida[:10]))
    variaveis = [linha["variavel"] for linha in top10]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=variaveis,
            x=[linha["posicao_media"] for linha in top10],
            orientation="h",
            name="Posição Média (menor é melhor)",
            marker_color="#4F46E5",
            text=[f"{linha['posicao_media']:.2f}º" for linha in top10],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Posição Média: %{x:.2f}º<extra></extra>",
        )
    )

    cores_metodos = ["#2563EB", "#0D9488", "#D97706", "#DC2626", "#7C3AED", "#16A34A", "#64748B"]
    for idx, chave in enumerate(metodos_selecionados):
        fig.add_trace(
            go.Scatter(
                y=variaveis,
                x=[linha["posicoes"].get(chave) for linha in top10],
                mode="markers",
                name=metodos_nomes[chave],
                marker=dict(size=10, color=cores_metodos[idx % len(cores_metodos)], line=dict(width=1, color="#FFFFFF")),
                hovertemplate=f"<b>%{{y}}</b><br>{metodos_nomes[chave]}: %{{x}}º lugar<extra></extra>",
            )
        )

    max_pos = max(
        max((p for linha in top10 for p in linha["posicoes"].values() if p is not None), default=10),
        10,
    )
    fig.update_layout(
        title=titulo,
        xaxis_title="Posição no Ranking (1º = mais relevante; menor posição média indica maior consistência)",
        yaxis_title="Variável Independente (Top 10 Híbrido)",
        yaxis=dict(categoryorder="array", categoryarray=variaveis),
        xaxis=dict(range=[0, max_pos + 2.5]),
        template="plotly_white",
        legend_title="Posição Média e Métodos",
        height=500,
        margin=dict(l=210, r=40, t=60, b=50),
    )
    return fig
