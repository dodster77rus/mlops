from types import SimpleNamespace

from haystack.dataclasses import ChatMessage

from extract_descriptions import build_index
from service import llm_chat, vector_store


def make_listing(listing_id, rooms):
    return {
        "id": listing_id,
        "rooms": rooms,
        "area": 55.0,
        "floor": 5,
        "total_floors": 12,
        "price": 20_000_000,
        "address": f"Тестовый адрес {listing_id}",
        "metro": "Перово",
        "description": "Квартира рядом с метро",
        "url": f"https://domclick.ru/card/{listing_id}",
        "source_file": "test.xlsx",
    }


def test_vector_index(tmp_path, monkeypatch):
    listings = [
        make_listing("1", 1),
        make_listing("2", 2),
        make_listing("3", 3),
    ]

    vectors = [
        [1.0, 0.0, 0.0],
        [0.8, 0.2, 0.0],
        [0.0, 0.0, 1.0],
    ]

    def fake_embed(texts, **kwargs):
        if kwargs.get("query"):
            return [[1.0, 0.0, 0.0]]

        return vectors

    monkeypatch.setattr(
        vector_store,
        "embed_texts",
        fake_embed,
    )

    db_path = str(tmp_path / "listings.db")

    dimension = build_index(listings, db_path)

    assert dimension == 3

    results = vector_store.find_listings(
        "Квартира рядом с метро",
        db_path=db_path,
    )

    assert len(results) == 3
    assert results[0]["id"] == "1"

    distances = [
        row["distance"] for row in results
    ]

    assert distances == sorted(distances)

    filtered = vector_store.find_listings(
        "Двухкомнатная квартира",
        db_path=db_path,
    )

    assert len(filtered) == 1
    assert filtered[0]["rooms"] == 2

    empty = vector_store.find_listings(
        "Квартира на 99 комнат",
        db_path=db_path,
    )

    assert empty == []


def test_extract_rooms():
    assert vector_store.extract_rooms("Студия") == 0
    assert vector_store.extract_rooms("Однокомнатная") == 1
    assert vector_store.extract_rooms("Двухкомнатная") == 2
    assert vector_store.extract_rooms("Трёхкомнатная") == 3
    assert vector_store.extract_rooms("4 комнаты") == 4

    assert vector_store.extract_rooms(
        "Квартира рядом с метро"
    ) is None


def test_rag_answer(monkeypatch):
    listing = make_listing("2", 2)

    monkeypatch.setattr(
        vector_store,
        "find_listings",
        lambda *args, **kwargs: [listing],
    )

    def fake_run(data):
        prompt = data["prompt"]

        assert prompt["question"] == "Подбери квартиру"
        assert len(prompt["documents"]) == 1

        assert (
            listing["address"]
            in prompt["documents"][0].content
        )

        return {
            "llm": {
                "replies": [
                    ChatMessage.from_assistant(
                        "Найдена подходящая квартира."
                    )
                ]
            }
        }

    monkeypatch.setattr(
        llm_chat,
        "build_pipeline",
        lambda *args: SimpleNamespace(run=fake_run),
    )

    result = llm_chat.ask("Подбери квартиру")

    assert result["answer"] == (
        "Найдена подходящая квартира."
    )

    assert result["documents"] == [listing]


def test_rag_no_documents(monkeypatch):
    monkeypatch.setattr(
        vector_store,
        "find_listings",
        lambda *args, **kwargs: [],
    )

    def unexpected_pipeline(*args):
        raise AssertionError(
            "LLM не должна вызываться без документов"
        )

    monkeypatch.setattr(
        llm_chat,
        "build_pipeline",
        unexpected_pipeline,
    )

    result = llm_chat.ask("Квартира на 99 комнат")

    assert result["documents"] == []
    assert "не найдено" in result["answer"]
