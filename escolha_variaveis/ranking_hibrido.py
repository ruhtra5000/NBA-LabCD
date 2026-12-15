import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.linear_model import Lasso
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

METODOS_DISPONIVEIS = {
    "pearson": "Pearson",
    "spearman": "Spearman",
    "significancia": "p-value (Significância)",
    "vif": "VIF (Menor Colinearidade)",
    "mutual_information": "Mutual Information",
    "random_forest": "Random Forest",
    "lasso": "LASSO",
}

METODOS_PADRAO = ["pearson", "spearman", "random_forest", "lasso"]


def _rankingCompletoPearson(dados: pd.DataFrame, variavel_alvo: str, variaveis_numericas: list) -> list:
    corr = (
        dados[variaveis_numericas]
        .corr(method="pearson")[variavel_alvo]
        .drop(labels=[variavel_alvo], errors="ignore")
        .dropna()
    )
    return corr.abs().sort_values(ascending=False, kind="stable").index.tolist()


def _rankingCompletoSpearman(dados: pd.DataFrame, variavel_alvo: str, variaveis_numericas: list) -> list:
    corr = (
        dados[variaveis_numericas]
        .corr(method="spearman")[variavel_alvo]
        .drop(labels=[variavel_alvo], errors="ignore")
        .dropna()
    )
    return corr.abs().sort_values(ascending=False, kind="stable").index.tolist()


def _rankingCompletoSignificancia(dados: pd.DataFrame, variavel_alvo: str, variaveis_numericas: list) -> list:
    p_valores = {}
    for var in variaveis_numericas:
        if var == variavel_alvo:
            continue
        pares = dados[[variavel_alvo, var]].dropna()
        if len(pares) < 3 or pares[variavel_alvo].nunique() < 2 or pares[var].nunique() < 2:
            continue
        _, p_val = pearsonr(pares[variavel_alvo], pares[var])
        p_valores[var] = p_val
    return pd.Series(p_valores, dtype=float).sort_values(ascending=True, kind="stable").index.tolist()


def _rankingCompletoVif(dados: pd.DataFrame, variavel_alvo: str, variaveis_numericas: list) -> tuple[list, pd.Series]:
    limpo = dados[variaveis_numericas].replace([np.inf, -np.inf], np.nan)
    colunas_validas = limpo.columns[limpo.nunique() > 1].union([variavel_alvo], sort=False)
    limpo = limpo[colunas_validas].dropna()
    preditoras = limpo.drop(columns=variavel_alvo)
    preditoras = preditoras.loc[:, preditoras.nunique() > 1]

    if preditoras.empty or len(limpo) < 3 or len(limpo) <= preditoras.shape[1]:
        return [], pd.Series(dtype=float)

    valores = preditoras.to_numpy(dtype=float)
    valores = (valores - valores.mean(axis=0)) / valores.std(axis=0)

    fatores = []
    for indice in range(valores.shape[1]):
        pred = valores[:, indice]
        demais = np.delete(valores, indice, axis=1)
        coef, *_ = np.linalg.lstsq(demais, pred, rcond=None)
        res = pred - demais @ coef
        frac_res = (res @ res) / (pred @ pred)
        fatores.append(np.inf if frac_res <= np.finfo(float).eps else max(1.0, 1.0 / frac_res))

    serie_vif = pd.Series(fatores, index=preditoras.columns).sort_values(kind="stable")
    return serie_vif.index.tolist(), serie_vif


def _rankingCompletoMutualInfo(dados: pd.DataFrame, variavel_alvo: str, variaveis_numericas: list) -> list:
    limpo = dados[variaveis_numericas].replace([np.inf, -np.inf], np.nan)
    colunas_validas = limpo.columns[limpo.nunique() > 1].union([variavel_alvo], sort=False)
    limpo = limpo[colunas_validas].dropna()
    preditoras = limpo.drop(columns=variavel_alvo)
    preditoras = preditoras.loc[:, preditoras.nunique() > 1]
    alvo = limpo[variavel_alvo]

    if preditoras.empty or len(limpo) < 4 or alvo.nunique() < 2:
        return []

    estimar = mutual_info_classif if variavel_alvo == "resultado" else mutual_info_regression
    info = estimar(
        preditoras,
        alvo,
        discrete_features=preditoras.columns == "resultado",
        n_neighbors=3,
        random_state=42,
    )
    return pd.Series(info, index=preditoras.columns).sort_values(ascending=False, kind="stable").index.tolist()


def _rankingCompletoRandomForest(dados: pd.DataFrame, variavel_alvo: str, variaveis_numericas: list) -> list:
    limpo = dados[variaveis_numericas].replace([np.inf, -np.inf], np.nan)
    colunas_validas = limpo.columns[limpo.nunique() > 1].union([variavel_alvo], sort=False)
    limpo = limpo[colunas_validas].dropna()
    preditoras = limpo.drop(columns=variavel_alvo)
    preditoras = preditoras.loc[:, preditoras.nunique() > 1]
    alvo = limpo[variavel_alvo]

    if preditoras.empty or len(limpo) < 6 or alvo.nunique() < 2:
        return []

    floresta = RandomForestClassifier if variavel_alvo == "resultado" else RandomForestRegressor
    modelo = floresta(n_estimators=100, max_features="sqrt", min_samples_leaf=3, random_state=42)
    modelo.fit(preditoras, alvo)
    return (
        pd.Series(modelo.feature_importances_, index=preditoras.columns)
        .sort_values(ascending=False, kind="stable")
        .index.tolist()
    )


def _rankingCompletoLasso(dados: pd.DataFrame, variavel_alvo: str, variaveis_numericas: list) -> list:
    ordenado = dados.sort_values("data_partida", kind="stable") if "data_partida" in dados else dados
    limpo = ordenado[variaveis_numericas].replace([np.inf, -np.inf], np.nan)
    colunas_validas = limpo.columns[limpo.nunique() > 1].union([variavel_alvo], sort=False)
    limpo = limpo[colunas_validas].dropna()
    preditoras = limpo.drop(columns=variavel_alvo)
    preditoras = preditoras.loc[:, preditoras.nunique() > 1]
    alvo = limpo[variavel_alvo]

    if preditoras.empty or len(limpo) < 6 or alvo.nunique() < 2:
        return []

    valores = preditoras.to_numpy(dtype=float)
    y = alvo.to_numpy(dtype=float)
    separador = TimeSeriesSplit(n_splits=5, test_size=max(1, len(limpo) // 10))
    divisoes = [
        (tr, val)
        for tr, val in separador.split(valores)
        if y[tr].min() < y[tr].max()
    ]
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
        busca.fit(valores, y)
        modelo = busca.best_estimator_
    else:
        modelo.fit(valores, y)

    coef = pd.Series(modelo.regressor_.named_steps["lasso"].coef_, index=preditoras.columns)
    return coef.abs().sort_values(ascending=False, kind="stable").index.tolist()


def calcularRankingHibrido(
    df: pd.DataFrame,
    time: str,
    variavel_alvo: str,
    variaveis_numericas: list,
    metodos_selecionados: list,
) -> list:
    if variavel_alvo not in variaveis_numericas:
        raise ValueError("Variável alvo inválida.")

    metodos = [m for m in metodos_selecionados if m in METODOS_DISPONIVEIS]
    if not metodos:
        metodos = METODOS_PADRAO.copy()

    dados = df[df["nome_time"] == time].copy()

    rankings_por_metodo = {}
    for metodo in metodos:
        if metodo == "pearson":
            ordem = _rankingCompletoPearson(dados, variavel_alvo, variaveis_numericas)
        elif metodo == "spearman":
            ordem = _rankingCompletoSpearman(dados, variavel_alvo, variaveis_numericas)
        elif metodo == "significancia":
            ordem = _rankingCompletoSignificancia(dados, variavel_alvo, variaveis_numericas)
        elif metodo == "vif":
            ordem, _ = _rankingCompletoVif(dados, variavel_alvo, variaveis_numericas)
        elif metodo == "mutual_information":
            ordem = _rankingCompletoMutualInfo(dados, variavel_alvo, variaveis_numericas)
        elif metodo == "random_forest":
            ordem = _rankingCompletoRandomForest(dados, variavel_alvo, variaveis_numericas)
        elif metodo == "lasso":
            ordem = _rankingCompletoLasso(dados, variavel_alvo, variaveis_numericas)
        else:
            ordem = []

        rankings_por_metodo[metodo] = {var: pos for pos, var in enumerate(ordem, start=1)}

    candidatas = [v for v in variaveis_numericas if v != variavel_alvo]
    tabela = []
    for var in candidatas:
        posicoes = {m: rankings_por_metodo[m].get(var) for m in metodos}
        validas = [p for p in posicoes.values() if p is not None]
        if not validas:
            continue

        media_pos = float(np.mean(validas))
        dp_pos = float(np.std(validas, ddof=0))
        em_top5 = sum(1 for p in validas if p <= 5)

        if dp_pos <= 2.0 and media_pos <= 5.0:
            consistencia = "Alta consistência no topo"
        elif dp_pos <= 3.5:
            consistencia = "Consistência moderada"
        else:
            consistencia = "Divergência entre métodos"

        tabela.append({
            "variavel": var,
            "posicoes": posicoes,
            "posicao_media": media_pos,
            "desvio_posicoes": dp_pos,
            "vezes_top5": em_top5,
            "total_metodos": len(validas),
            "consistencia": consistencia,
        })

    tabela.sort(key=lambda item: (item["posicao_media"], item["desvio_posicoes"], item["variavel"]))
    return tabela


def diagnosticarProblemasSelecao(
    df: pd.DataFrame,
    time: str,
    variavel_alvo: str,
    variaveis_numericas: list,
) -> dict:
    dados = df[df["nome_time"] == time].copy()
    _, serie_vif = _rankingCompletoVif(dados, variavel_alvo, variaveis_numericas)

    vif_infinito = serie_vif[~np.isfinite(serie_vif)].index.tolist() if not serie_vif.empty else []
    vif_alto = serie_vif[(np.isfinite(serie_vif)) & (serie_vif >= 10)].index.tolist() if not serie_vif.empty else []

    preditoras = [v for v in variaveis_numericas if v != variavel_alvo]
    baixa_var = []
    assimetricas = []
    com_outliers = []

    for col in preditoras:
        s = dados[col].dropna()
        if s.nunique() <= 1 or (s.std(ddof=1) == 0):
            baixa_var.append(col)
            continue
        if abs(float(s.skew())) >= 1.0:
            assimetricas.append(f"{col} (G₁={s.skew():.2f})")
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        n_out = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
        if n_out > 0:
            com_outliers.append(f"{col} ({n_out})")

    ausentes_total = int(dados[variaveis_numericas].isna().sum().sum())
    escalas_min = float(dados[preditoras].std(ddof=1).min()) if preditoras else 0.0
    escalas_max = float(dados[preditoras].std(ddof=1).max()) if preditoras else 0.0

    return {
        "n_partidas": len(dados),
        "vif_infinito": vif_infinito,
        "vif_alto": vif_alto,
        "baixa_variabilidade": baixa_var,
        "assimetricas_fortes": assimetricas,
        "com_outliers": com_outliers,
        "ausentes_total": ausentes_total,
        "escala_min_dp": escalas_min,
        "escala_max_dp": escalas_max,
    }
