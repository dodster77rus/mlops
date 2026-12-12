from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


DATA_PATH = Path("features/all_features.csv")
TRAIN_PATH = Path("features/train.csv")
TEST_PATH = Path("features/test.csv")

FEATURES = ["rooms", "area", "floor", "total_floors"]
TARGET = "price"

RANDOM_STATE = 42
TEST_SIZE = 0.2


def main():
    df = pd.read_csv(DATA_PATH)
    initial_count = len(df)

    # Проверка качества данных
    df = df.drop_duplicates(subset=["id"])
    df = df.dropna(subset=FEATURES + [TARGET, "address"])

    df = df[
        (df["price"] > 0)
        & (df["area"] > 0)
        & (df["rooms"] >= 0)
        & (df["floor"] > 0)
        & (df["total_floors"] > 0)
        & (df["floor"] <= df["total_floors"])
    ].copy()

    # Нормализация адресов для группировки зданий
    df["building_group"] = (
        df["address"]
        .astype(str)
        .str.lower()
        .str.replace("ё", "е")
        .str.replace(r"[,\s]+", " ", regex=True)
        .str.strip()
    )

    df = df[df["building_group"] != ""].copy()

    # Разделение выборки по группам зданий
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    train_idx, test_idx = next(
        splitter.split(df, groups=df["building_group"])
    )

    train = df.iloc[train_idx].copy()
    test = df.iloc[test_idx].copy()

    # Проверка отсутствия пересечений
    train_groups = set(train["building_group"])
    test_groups = set(test["building_group"])

    overlap = train_groups & test_groups

    assert not overlap, "Обнаружена утечка данных"
    assert train_groups and test_groups
    assert len(train_groups) >= 5, "Недостаточно групп для CV"

    # Сохраняем только необходимые для обучения поля
    columns = ["id", "building_group"] + FEATURES + [TARGET]

    train[columns].to_csv(TRAIN_PATH, index=False)
    test[columns].to_csv(TEST_PATH, index=False)

    print(f"Исходных записей: {initial_count}")
    print(f"После проверки: {len(df)}")
    print(f"Исключено записей: {initial_count - len(df)}")
    print(f"Уникальных групп зданий: {df['building_group'].nunique()}")

    print("\nОбучающая выборка:")
    print(f"Записей: {len(train)}")
    print(f"Зданий: {len(train_groups)}")

    print("\nТестовая выборка:")
    print(f"Записей: {len(test)}")
    print(f"Зданий: {len(test_groups)}")

    print(f"\nПересечений по зданиям: {len(overlap)}")
    print(f"Медиана цены train: {train[TARGET].median():,.0f} руб.")

    print(f"\nСохранено: {TRAIN_PATH}")
    print(f"Сохранено: {TEST_PATH}")


if __name__ == "__main__":
    main()
