from flask import Blueprint, render_template, request
from analises.tratamento import df
from escolha_variaveis.pearson import calcularPearson
from escolha_variaveis.spearman import calcularSpearman
from escolha_variaveis.significancia import calcularSignificancia
from escolha_variaveis.vif import calcularVif
from escolha_variaveis.mutual_information import calcularInformacaoMutua
from escolha_variaveis.random_forest import calcularImportanciaRandomForest
from escolha_variaveis.lasso import calcularLasso

proj3_bp = Blueprint("proj3", __name__)


# AUXILIARES
def obterTimes():
    times = sorted(df["nome_time"].dropna().unique().tolist())

    return times

def obterVariaveis():
    colunas_excluir = [
        "id_time",
        "id_partida"
    ]

    variaveis = [
        coluna for coluna in df.select_dtypes(include="number").columns
        if coluna not in colunas_excluir
    ]

    return variaveis


# ROTAS
@proj3_bp.route("/proj3")
def projeto3():
    return render_template("projeto3/projeto3.html")

@proj3_bp.route("/pearson")
def pearson():
    times = obterTimes()
    variaveis = obterVariaveis()

    time_selecionado = request.args.get("time", times[0])
    variavel_selecionada = request.args.get("variavel", variaveis[0])

    resultados = None

    if time_selecionado in times and variavel_selecionada in variaveis:
        resultados = calcularPearson(
            df,
            time_selecionado,
            variavel_selecionada,
            variaveis
        )

    return render_template(
        "projeto3/pearson.html",
        times=times,
        variaveis=variaveis,
        time_selecionado=time_selecionado,
        variavel_selecionada=variavel_selecionada,
        resultados=resultados
    )

@proj3_bp.route("/spearman")
def spearman():
    times = obterTimes()
    variaveis = obterVariaveis()

    time_selecionado = request.args.get("time", times[0])
    variavel_selecionada = request.args.get("variavel", variaveis[0])

    resultados = None
    
    if time_selecionado in times and variavel_selecionada in variaveis:
        resultados = calcularSpearman(
            df,
            time_selecionado,
            variavel_selecionada,
            variaveis
        )

    return render_template(
        "projeto3/spearman.html",
        times=times,
        variaveis=variaveis,
        time_selecionado=time_selecionado,
        variavel_selecionada=variavel_selecionada,
        resultados=resultados
    )

@proj3_bp.route("/significancia")
def significancia():
    times = obterTimes()
    variaveis = obterVariaveis()

    time_selecionado = request.args.get("time", times[0])
    variavel_selecionada = request.args.get("variavel", variaveis[0])

    resultados = None

    if time_selecionado in times and variavel_selecionada in variaveis:
        resultados = calcularSignificancia(
            df, 
            time_selecionado, 
            variavel_selecionada, 
            variaveis
        )

    return render_template(
        "projeto3/significancia.html",
        times=times,
        variaveis=variaveis,
        time_selecionado=time_selecionado,
        variavel_selecionada=variavel_selecionada,
        resultados=resultados
    )

@proj3_bp.route("/vif")
def vif():
    times = obterTimes()
    variaveis = obterVariaveis()

    time_selecionado = request.args.get("time", times[0])
    variavel_selecionada = request.args.get("variavel", variaveis[0])

    resultados = None

    if time_selecionado in times and variavel_selecionada in variaveis:
        resultados = calcularVif(
            df,
            time_selecionado,
            variavel_selecionada,
            variaveis
        )

    return render_template(
        "projeto3/vif.html",
        times=times,
        variaveis=variaveis,
        time_selecionado=time_selecionado,
        variavel_selecionada=variavel_selecionada,
        resultados=resultados
    )

@proj3_bp.route("/mutual_information")
def mutual_information():
    times = obterTimes()
    variaveis = obterVariaveis()

    time_selecionado = request.args.get("time", times[0])
    variavel_selecionada = request.args.get("variavel", variaveis[0])

    resultados = None

    if time_selecionado in times and variavel_selecionada in variaveis:
        resultados = calcularInformacaoMutua(
            df,
            time_selecionado,
            variavel_selecionada,
            variaveis
        )

    return render_template(
        "projeto3/mutual_information.html",
        times=times,
        variaveis=variaveis,
        time_selecionado=time_selecionado,
        variavel_selecionada=variavel_selecionada,
        resultados=resultados
    )

@proj3_bp.route("/random_forest")
def random_forest():
    times = obterTimes()
    variaveis = obterVariaveis()

    time_selecionado = request.args.get("time", times[0])
    variavel_selecionada = request.args.get("variavel", variaveis[0])

    resultados = None

    if time_selecionado in times and variavel_selecionada in variaveis:
        resultados = calcularImportanciaRandomForest(
            df,
            time_selecionado,
            variavel_selecionada,
            variaveis
        )

    return render_template(
        "projeto3/random_forest.html",
        times=times,
        variaveis=variaveis,
        time_selecionado=time_selecionado,
        variavel_selecionada=variavel_selecionada,
        resultados=resultados
    )

@proj3_bp.route("/lasso")
def lasso():
    times = obterTimes()
    variaveis = obterVariaveis()

    time_selecionado = request.args.get("time", times[0])
    variavel_selecionada = request.args.get("variavel", variaveis[0])

    resultados = None

    if time_selecionado in times and variavel_selecionada in variaveis:
        resultados = calcularLasso(
            df,
            time_selecionado,
            variavel_selecionada,
            variaveis
        )

    return render_template(
        "projeto3/lasso.html",
        times=times,
        variaveis=variaveis,
        time_selecionado=time_selecionado,
        variavel_selecionada=variavel_selecionada,
        resultados=resultados
    )
