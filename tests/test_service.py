
import pandas as pd
import pytest

from sklearn.linear_model import Ridge

from service import monitoring
from service import predict as prediction_models


TOKEN = "test-ci-token"

HEADERS = {
    "Authorization": f"Bearer {TOKEN}",
}

PAYLOAD = {
    "rooms": 2,
    "area": 55.0,
    "floor": 5,
    "total_floors": 12,
}


@pytest.fixture
def client(tmp_path, monkeypatch):
    """Тестовый клиент с изолированной БД."""

    monkeypatch.setattr(
        monitoring,
        "DB_PATH",
        str(tmp_path / "test_predictions.db"),
    )

    from service import app as flask_app

    monitoring.init_db()

    monkeypatch.setitem(
        flask_app.tokens,
        TOKEN,
        "ci_user",
    )

    # Небольшая модель для автономного тестирования.
    X = pd.DataFrame(
        [
            [1, 35.0, 3, 9],
            [2, 55.0, 5, 12],
            [3, 85.0, 7, 17],
            [4, 120.0, 10, 25],
        ],
        columns=prediction_models.FEATURES,
    )

    y = [
        12_000_000,
        20_000_000,
        30_000_000,
        43_000_000,
    ]

    model = Ridge(alpha=1.0).fit(X, y)

    # Подменяем только загрузку модели из MLflow.
    monkeypatch.setattr(
        prediction_models,
        "load_champion",
        lambda: model,
    )

    monkeypatch.setitem(
        flask_app.app.config,
        "predict",
        prediction_models.mlflow_champion,
    )

    monkeypatch.setitem(
        flask_app.app.config,
        "model_name",
        "ci_ridge_model",
    )

    monkeypatch.setitem(
        flask_app.app.config,
        "TESTING",
        True,
    )

    with flask_app.app.test_client() as test_client:
        yield test_client


def test_baseline_predictor():
    X = [
        [1, 35.0, 3, 9],
        [2, 55.0, 5, 12],
    ]

    predictions = prediction_models.baseline_const(X)

    assert predictions == [
        10_000_000,
        10_000_000,
    ]


def test_api_prediction(client):
    response = client.post(
        "/api/numbers",
        json=PAYLOAD,
        headers=HEADERS,
    )

    assert response.status_code == 200

    body = response.get_json()

    assert body["status"] == "success"
    assert isinstance(body["data"], int)
    assert 1_000_000 < body["data"] < 100_000_000


def test_api_unauthorized(client):
    response = client.post(
        "/api/numbers",
        json=PAYLOAD,
    )

    assert response.status_code == 401

    _, stats = monitoring.get_dashboard_data()

    assert stats["total"] == 0


def test_invalid_input(client):
    invalid_payload = {
        **PAYLOAD,
        "floor": 15,
        "total_floors": 9,
    }

    response = client.post(
        "/api/numbers",
        json=invalid_payload,
        headers=HEADERS,
    )

    assert response.status_code == 400
    assert response.get_json()["status"] == "error"

    records, stats = monitoring.get_dashboard_data()

    assert stats["total"] == 1
    assert stats["error_count"] == 1
    assert records[0]["status"] == "error"
    assert records[0]["prediction"] is None


def test_model_error(client, monkeypatch):
    def broken_predictor(X):
        raise RuntimeError("Test model failure")

    monkeypatch.setitem(
        client.application.config,
        "predict",
        broken_predictor,
    )

    response = client.post(
        "/api/numbers",
        json=PAYLOAD,
        headers=HEADERS,
    )

    assert response.status_code == 500
    assert response.get_json()["status"] == "error"

    records, stats = monitoring.get_dashboard_data()

    assert stats["error_count"] == 1
    assert records[0]["error"] == "Test model failure"


def test_dashboard(client):
    response = client.post(
        "/api/numbers",
        json=PAYLOAD,
        headers=HEADERS,
    )

    assert response.status_code == 200

    price = response.get_json()["data"]

    invalid_payload = {
        **PAYLOAD,
        "area": -10,
    }

    error_response = client.post(
        "/api/numbers",
        json=invalid_payload,
        headers=HEADERS,
    )

    assert error_response.status_code == 400

    records, stats = monitoring.get_dashboard_data()

    assert stats["total"] == 2
    assert stats["ok_count"] == 1
    assert stats["error_count"] == 1
    assert stats["error_rate"] == 50.0
    assert stats["avg_price"] == price
    assert stats["avg_latency"] >= 0
    assert stats["p95_latency"] >= 0

    successful_record = records[1]

    assert successful_record["prediction"] == price
    assert successful_record["model"] == "ci_ridge_model"
    assert successful_record["features"] == PAYLOAD

    dashboard = client.get("/dashboard")

    assert dashboard.status_code == 200

    html = dashboard.get_data(as_text=True)

    assert "ci_ridge_model" in html
    assert "50.0%" in html
    assert "ERROR" in html


def test_empty_dashboard(client):
    records, stats = monitoring.get_dashboard_data()

    assert records == []
    assert stats["total"] == 0
    assert stats["error_rate"] == 0

    response = client.get("/dashboard")

    assert response.status_code == 200
    assert (
        "История запросов пока отсутствует"
        in response.get_data(as_text=True)
    )

def test_chat_api(client, monkeypatch):
    from service import llm_chat

    monkeypatch.setattr(
        llm_chat,
        "ask",
        lambda question: {
            "answer": "Найдена квартира.",
            "documents": [],
        },
    )

    response = client.post(
        "/api/chat",
        json={"question": "Квартира рядом с метро"},
        headers=HEADERS,
    )

    assert response.status_code == 200

    body = response.get_json()

    assert body["status"] == "success"
    assert body["data"]["answer"] == "Найдена квартира."


def test_chat_unauthorized(client):
    response = client.post(
        "/api/chat",
        json={"question": "Подбери квартиру"},
    )

    assert response.status_code == 401


def test_chat_invalid_input(client):
    payloads = [
        {},
        {"question": ""},
        {"question": "   "},
        {"question": 123},
        {"question": "a" * 2001},
        [],
    ]

    for payload in payloads:
        response = client.post(
            "/api/chat",
            json=payload,
            headers=HEADERS,
        )

        assert response.status_code == 400


def test_chat_unavailable(client, monkeypatch):
    from service import llm_chat

    def broken_chat(question):
        raise ConnectionError("Ollama unavailable")

    monkeypatch.setattr(
        llm_chat,
        "ask",
        broken_chat,
    )

    response = client.post(
        "/api/chat",
        json={"question": "Подбери квартиру"},
        headers=HEADERS,
    )

    assert response.status_code == 503
    assert response.get_json()["status"] == "error"
