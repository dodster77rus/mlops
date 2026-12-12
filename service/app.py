import argparse
from logging.config import dictConfig
from time import perf_counter

from flask import Flask, render_template, request

try:
    from . import predict as prediction_models
    from . import monitoring
    from . import llm_chat
except ImportError:
    import predict as prediction_models
    import monitoring
    import llm_chat

import os

dictConfig(
    {
        "version": 1,
        "formatters": {
            "default": {
                "format": "[%(asctime)s] %(levelname)s in %(module)s: %(message)s",
            }
        },
        "handlers": {
            "console": {
                "class": "logging.StreamHandler",
                "stream": "ext://sys.stdout",
                "formatter": "default",
            },
            "file": {
                "class": "logging.FileHandler",
                "filename": "service/flask.log",
                "formatter": "default",
            },
        },
        "root": {"level": "DEBUG", "handlers": ["console", "file"]},
    }
)

app = Flask(__name__)

import dotenv
config = {
    **dotenv.dotenv_values('.env.example'),
    **{k: v for k, v in dotenv.dotenv_values('.env').items() if v is not None},
}

for key in (
    "OLLAMA_URL",
    "OLLAMA_EMBED_MODEL",
    "OLLAMA_LLM_MODEL",
    "LISTINGS_DB_PATH",
    "RAG_TOP_K",
):
    if config.get(key):
        os.environ.setdefault(key, config[key])

from flask_cors import CORS
cors = CORS(app, resources={r"/api/*": {"origins": config.get("ORIGIN", "http://localhost:5000")}})

from flask_httpauth import HTTPTokenAuth
auth = HTTPTokenAuth(scheme='Bearer')
tokens = { config['APP_TOKEN']: "user1", }

@auth.verify_token
def verify_token(token):
    if token in tokens:
        return tokens[token]

import joblib

# Модель по умолчанию задаётся в .env
MODEL_NAME = config.get("MODEL_NAME", "baseline_const")


def load_predictor(name):
    """Возвращает predict(X) по имени модели из predict.py или пути к .pkl."""
    if name in prediction_models.MODELS:
        return prediction_models.MODELS[name]
    return joblib.load(name).predict


app.config["predict"] = load_predictor(MODEL_NAME)
app.config["model_name"] = MODEL_NAME

monitoring.init_db()


# Маршрут для отображения формы
@app.route("/")
def index():
    return render_template("index.html")


# Маршрут для обработки данных формы
@app.route("/api/numbers", methods=["POST"])
@auth.login_required
def process_numbers():
    started = perf_counter()

    data = request.get_json(silent=True)

    raw_input = {
        name: data.get(name)
        for name in prediction_models.FEATURES
    } if isinstance(data, dict) else {}

    features = None
    price = None
    error = None
    status = "success"
    http_status = 200

    try:
        features = {
            "rooms": int(raw_input["rooms"]),
            "area": float(raw_input["area"]),
            "floor": int(raw_input["floor"]),
            "total_floors": int(raw_input["total_floors"]),
        }

        if (
            features["rooms"] < 0
            or not 0 < features["area"] < float("inf")
            or features["floor"] <= 0
            or features["total_floors"] <= 0
            or features["floor"] > features["total_floors"]
        ):
            raise ValueError("Некорректные параметры квартиры")

    except (ValueError, KeyError, TypeError, OverflowError):
        status = "error"
        error = "Некорректные параметры квартиры"
        http_status = 400

    if status == "success":
        row = [
            features[name]
            for name in prediction_models.FEATURES
        ]

        try:
            price = int(app.config["predict"]([row])[0])

            if price <= 0:
                raise ValueError("Некорректный прогноз")

        except Exception as exc:
            app.logger.exception("Prediction error")
            status = "error"
            error = str(exc)
            price = None
            http_status = 500

    latency_ms = (perf_counter() - started) * 1000

    monitoring.log_prediction(
        model=app.config["model_name"],
        raw_input=raw_input,
        features=features,
        prediction=price,
        status=status,
        latency_ms=latency_ms,
        error=error,
    )

    if status == "error":
        return {
            "status": "error",
            "data": (
                error if http_status == 400
                else "Ошибка выполнения прогноза"
            ),
        }, http_status

    return {
        "status": "success",
        "data": price,
    }


@app.route("/api/chat", methods=["POST"])
@auth.login_required
def chat():
    """Подбор квартир с помощью RAG-ассистента."""

    data = request.get_json(silent=True)

    question = (
        data.get("question")
        if isinstance(data, dict)
        else None
    )

    if not isinstance(question, str) or not question.strip():
        return {
            "status": "error",
            "data": "Введите вопрос",
        }, 400

    question = question.strip()

    if len(question) > 2000:
        return {
            "status": "error",
            "data": "Слишком длинный запрос",
        }, 400

    try:
        result = llm_chat.ask(question)

    except FileNotFoundError:
        return {
            "status": "error",
            "data": "Векторная база объявлений не подготовлена",
        }, 503

    except Exception:
        app.logger.exception("RAG chat error")

        return {
            "status": "error",
            "data": (
                "Не удалось получить ответ. "
                "Проверьте доступность Ollama и моделей."
            ),
        }, 503

    app.logger.info(
        "RAG request completed, documents: %d",
        len(result["documents"]),
    )

    return {
        "status": "success",
        "data": result,
    }

@app.route("/dashboard")
def dashboard():
    records, stats = monitoring.get_dashboard_data()

    return render_template(
        "dash.html",
        records=records,
        stats=stats,
        active_model=app.config["model_name"],
    )

if __name__ == "__main__":
    """Parse arguments and run lifecycle steps"""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-m",
        "--model",
        help="Имя модели из service/predict.py или путь к сохранённой .pkl модели",
        default=MODEL_NAME,
    )
    args = parser.parse_args()

    app.config["predict"] = load_predictor(args.model)
    app.config["model_name"] = args.model
    app.logger.info(f"Use model: {args.model}")
    app.run(debug=True, port=5500)
