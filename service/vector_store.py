
"""Работа с векторным хранилищем объявлений."""

import sqlite3

import sqlite_vec
from ollama import Client
from contextlib import closing
from pathlib import Path
import re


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

def search(conn, query_vector, top_k=DEFAULT_TOP_K):
    """Поиск ближайших объявлений по вектору запроса."""

    rows = conn.execute(
        """
        SELECT d.*, hits.distance
        FROM (
            SELECT listing_id, distance
            FROM listing_embeddings
            WHERE embedding MATCH ? AND k = ?
        ) AS hits
        JOIN listing_descriptions AS d
            ON d.id = hits.listing_id
        ORDER BY hits.distance
        """,
        (
            sqlite_vec.serialize_float32(query_vector),
            top_k,
        ),
    ).fetchall()

    return [dict(row) for row in rows]

def extract_rooms(question):
    """Извлекает явно указанное количество комнат."""

    text = question.lower().replace("ё", "е")

    matches = set()

    patterns = {
        0: r"\bстуди(?:я|ю|и|ей|й)\b",
        1: r"\bоднокомнат",
        2: r"\bдвухкомнат",
        3: r"\bтрехкомнат",
        4: r"\bчетырехкомнат",
        5: r"\bпятикомнат",
    }

    for rooms, pattern in patterns.items():
        if re.search(pattern, text):
            matches.add(rooms)

    for value in re.findall(
        r"\b(\d+)\s*[хx]?\s*[-–]?\s*комнат",
        text,
    ):
        matches.add(int(value))

    if len(matches) == 1:
        return matches.pop()

    return None

def find_listings(
    question,
    top_k=DEFAULT_TOP_K,
    db_path=DEFAULT_DB_PATH,
    model=DEFAULT_EMBED_MODEL,
    url=DEFAULT_OLLAMA_URL,
):
    """Семантический поиск объявлений по текстовому запросу."""

    question = question.strip()

    if not question:
        raise ValueError("Поисковый запрос не может быть пустым")

    if not 1 <= top_k <= 20:
        raise ValueError("top_k должен быть от 1 до 20")

    if not Path(db_path).is_file():
        raise FileNotFoundError(
            "Векторная база не найдена. "
            "Запустите python extract_descriptions.py"
        )

    with closing(connect(db_path)) as conn:
        meta = dict(conn.execute(
            "SELECT key, value FROM listing_index_meta"
        ).fetchall())

        if meta["embed_model"] != model:
            raise ValueError(
                "Модель эмбеддингов не соответствует индексу"
            )

        query_vector = embed_texts(
            [question],
            model=model,
            url=url,
            query=True,
        )[0]

        if len(query_vector) != int(meta["embed_dim"]):
            raise ValueError(
                "Размерность вектора не соответствует индексу"
            )

        rooms = extract_rooms(question)

        if rooms is None:
            return search(conn, query_vector, top_k)

        count = conn.execute(
            "SELECT COUNT(*) FROM listing_embeddings"
        ).fetchone()[0]

        if count == 0:
            return []

        candidates = search(conn, query_vector, count)

        filtered = [
            row for row in candidates
            if row["rooms"] == rooms
        ]

        return filtered[:top_k]
