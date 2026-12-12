
"""Работа с векторным хранилищем объявлений."""

import sqlite3

import sqlite_vec
from ollama import Client


DEFAULT_DB_PATH = "features/listings.db"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_EMBED_MODEL = "nomic-embed-text"
DEFAULT_TOP_K = 3


def connect(db_path=DEFAULT_DB_PATH):
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row

    try:
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.enable_load_extension(False)
    except Exception:
        conn.close()
        raise

    return conn


def build_content(row):
    """Формирует текст объявления для векторизации."""

    return (
        f"Адрес: {row['address']}. "
        f"Метро: {row['metro']}. "
        f"Количество комнат: {row['rooms']}. "
        f"Площадь: {row['area']} м². "
        f"Этаж: {row['floor']} из "
        f"{row['total_floors']}. "
        f"Цена: {row['price']} рублей.\n"
        f"Описание: {row['description']}"
    )


def embed_texts(
    texts,
    model=DEFAULT_EMBED_MODEL,
    url=DEFAULT_OLLAMA_URL,
    query=False,
):
    client = Client(host=url, timeout=120)

    prefix = (
        "search_query: " if query
        else "search_document: "
    )

    vectors = []
    batch_size = 16

    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]

        response = client.embed(
            model=model,
            input=[prefix + text for text in batch],
        )

        vectors.extend(response.embeddings)

    if len(vectors) != len(texts):
        raise RuntimeError(
            "Количество эмбеддингов не совпадает "
            "с количеством текстов"
        )

    return vectors
