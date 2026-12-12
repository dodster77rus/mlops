
"""Подготовка объявлений и построение векторного индекса."""

import argparse
import csv

from contextlib import closing
from pathlib import Path

import sqlite_vec

from service import vector_store


DATA_PATH = Path("features/all_features.csv")

COLUMNS = [
    "id",
    "rooms",
    "area",
    "floor",
    "total_floors",
    "price",
    "address",
    "metro",
    "description",
    "url",
    "source_file",
]


def load_listings(path=DATA_PATH):
    with open(path, encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)

        listings = [
            row for row in reader
            if row["description"].strip()
        ]

    if not listings:
        raise ValueError("Объявления с описаниями не найдены")

    return listings


def build_index(
    listings,
    db_path,
    model=vector_store.DEFAULT_EMBED_MODEL,
    url=vector_store.DEFAULT_OLLAMA_URL,
):
    texts = [
        vector_store.build_content(row)
        for row in listings
    ]

    print(f"Векторизация объявлений: {len(texts)}")

    vectors = vector_store.embed_texts(
        texts,
        model=model,
        url=url,
    )

    dimension = len(vectors[0])

    if any(len(vector) != dimension for vector in vectors):
        raise ValueError(
            "Размерности эмбеддингов не совпадают"
        )

    Path(db_path).parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with closing(vector_store.connect(db_path)) as conn:
        with conn:
            conn.execute("BEGIN")

            conn.execute("""
                CREATE TABLE IF NOT EXISTS listing_descriptions (
                    id TEXT PRIMARY KEY,
                    rooms INTEGER,
                    area REAL,
                    floor INTEGER,
                    total_floors INTEGER,
                    price INTEGER,
                    address TEXT,
                    metro TEXT,
                    description TEXT NOT NULL,
                    url TEXT,
                    source_file TEXT
                )
            """)

            conn.execute(
                "DELETE FROM listing_descriptions"
            )

            conn.execute(
                "DROP TABLE IF EXISTS listing_embeddings"
            )

            conn.execute(f"""
                CREATE VIRTUAL TABLE listing_embeddings
                USING vec0(
                    listing_id TEXT PRIMARY KEY,
                    embedding float[{dimension}]
                    distance_metric=cosine
                )
            """)

            columns = ", ".join(COLUMNS)
            placeholders = ", ".join(
                f":{column}" for column in COLUMNS
            )

            conn.executemany(
                f"""
                INSERT INTO listing_descriptions ({columns})
                VALUES ({placeholders})
                """,
                listings,
            )

            conn.executemany(
                """
                INSERT INTO listing_embeddings
                    (listing_id, embedding)
                VALUES (?, ?)
                """,
                [
                    (
                        row["id"],
                        sqlite_vec.serialize_float32(vector),
                    )
                    for row, vector in zip(
                        listings, vectors, strict=True
                    )
                ],
            )

            conn.execute("""
                CREATE TABLE IF NOT EXISTS listing_index_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
            """)

            conn.executemany(
                """
                INSERT OR REPLACE INTO listing_index_meta
                    (key, value)
                VALUES (?, ?)
                """,
                [
                    ("embed_model", model),
                    ("embed_dim", str(dimension)),
                ],
            )

    return dimension


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--db",
        default=vector_store.DEFAULT_DB_PATH,
    )

    parser.add_argument(
        "--embed-model",
        default=vector_store.DEFAULT_EMBED_MODEL,
    )

    parser.add_argument(
        "--ollama-url",
        default=vector_store.DEFAULT_OLLAMA_URL,
    )

    args = parser.parse_args()

    listings = load_listings()

    dimension = build_index(
        listings,
        args.db,
        model=args.embed_model,
        url=args.ollama_url,
    )

    print(f"Объявлений сохранено: {len(listings)}")
    print(f"Эмбеддингов создано: {len(listings)}")
    print(f"Размерность вектора: {dimension}")
    print(f"Модель эмбеддингов: {args.embed_model}")
    print(f"База данных: {args.db}")


if __name__ == "__main__":
    main()
