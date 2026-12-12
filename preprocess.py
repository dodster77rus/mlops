import re
from pathlib import Path

import pandas as pd


DATA_DIR = Path("data")
OUTPUT_DIR = Path("features")
OUTPUT_FILE = OUTPUT_DIR / "all_features.csv"

NUMERIC_COLUMNS = ["rooms", "area", "floor", "total_floors", "price"]


def get_column(df, name):
    """Получение столбца с учетом возможного отсутствия."""
    if name in df.columns:
        return df[name].fillna("").astype(str).str.strip()

    return pd.Series("", index=df.index, dtype=str)


def parse_rooms(value):
    """Извлечение количества комнат."""
    if "студи" in value.lower():
        return 0

    match = re.search(r"(\d+)\s*[-–]?\s*комн", value, re.IGNORECASE)
    return int(match.group(1)) if match else None


def parse_area(value):
    """Преобразование площади в число."""
    match = re.search(r"(\d+(?:[.,]\d+)?)", value)
    return float(match.group(1).replace(",", ".")) if match else None


def parse_price(value):
    """Преобразование стоимости в число."""
    value = re.sub(r"\D", "", value)
    return int(value) if value else None


def process_file(path):
    """Обработка одного Excel-файла."""
    df = pd.read_excel(path, dtype=str)

    result = pd.DataFrame(index=df.index)

    result["url"] = get_column(df, "sNO6x href")
    result["id"] = result["url"].str.extract(
        r"sale__flat__(\d+)", expand=False
    )

    result["rooms"] = get_column(df, "s6KKu").apply(parse_rooms)
    result["area"] = get_column(df, "s6KKu 2").apply(parse_area)

    floors = get_column(df, "s6KKu 3").str.extract(
        r"(\d+)\s*/\s*(\d+)"
    )

    result["floor"] = pd.to_numeric(floors[0], errors="coerce")
    result["total_floors"] = pd.to_numeric(floors[1], errors="coerce")

    result["price"] = get_column(df, "s5oAg").apply(parse_price)
    result["address"] = get_column(df, "sS4xs")
    result["metro"] = get_column(df, "sgzUn")

    description = get_column(df, "s7NDB")
    alternative = get_column(df, "sufRA")

    result["description"] = description.where(
        description.str.len() >= alternative.str.len(),
        alternative,
    )

    result["source_file"] = path.name

    return result.dropna(subset=["id"])


def main():
    files = sorted(DATA_DIR.glob("*.xlsx"))

    if not files:
        raise FileNotFoundError("Исходные Excel-файлы не найдены")

    frames = []

    for path in files:
        df = process_file(path)
        frames.append(df)
        print(f"{path.name}: {len(df)} записей")

    result = pd.concat(frames, ignore_index=True)
    total = len(result)

    # При наличии дублей сохраняем наиболее полную запись.
    result["_completeness"] = (
        result[NUMERIC_COLUMNS].notna().sum(axis=1)
        + result["description"].ne("").astype(int)
        + result["address"].ne("").astype(int)
    )

    result = (
        result.sort_values("_completeness", ascending=False, kind="stable")
        .drop_duplicates(subset=["id"])
        .drop(columns=["_completeness"])
        .sort_values("id")
        .reset_index(drop=True)
    )

    for column in ["rooms", "floor", "total_floors", "price"]:
        result[column] = result[column].astype("Int64")

    result = result[
        [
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
    ]

    OUTPUT_DIR.mkdir(exist_ok=True)
    result.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

    print(f"\nВсего обработано: {total}")
    print(f"Удалено дублей: {total - len(result)}")
    print(f"Уникальных объявлений: {len(result)}")
    print(f"Результат сохранен: {OUTPUT_FILE}")

    print("\nПропуски в числовых признаках:")
    print(result[NUMERIC_COLUMNS].isna().sum())


if __name__ == "__main__":
    main()
