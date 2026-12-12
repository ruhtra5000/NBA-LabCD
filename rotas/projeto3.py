from flask import Blueprint, render_template, request

proj3_bp = Blueprint("proj3", __name__)


# ROTAS
@proj3_bp.route("/proj3")
def projeto3():
    return render_template("projeto3/projeto3.html")