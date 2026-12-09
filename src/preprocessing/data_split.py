from itertools import combinations
from sklearn.model_selection import StratifiedGroupKFold

import pandas as pd


def select_test_drivers(mapping: pd.DataFrame) -> list[str]:
    group_driver_counts = mapping.groupby("önerilen çekim grubu")[
        "driver_id"
    ].nunique()

    if (group_driver_counts > 1).any():
        raise ValueError("Aynı çekim grubu birden fazla sürücüye atanmış.")

    counts = pd.crosstab(mapping["driver_id"], mapping["sınıf"]).sort_index()
    total_videos = counts.to_numpy().sum()
    overall_class_ratios = counts.sum(axis=0) / total_videos

    best_drivers = None
    best_score = float("inf")

    for drivers in combinations(counts.index, 4):
        test_counts = counts.loc[list(drivers)].sum(axis=0)
        test_total = test_counts.sum()

        size_error = abs(test_total / total_videos - 0.20)
        class_error = (
            test_counts / test_total - overall_class_ratios
        ).abs().mean()

        score = size_error + class_error

        if score < best_score:
            best_score = score
            best_drivers = list(drivers)

    return best_drivers


def assign_folds(
    mapping: pd.DataFrame,
    test_drivers: list[str],
) -> pd.DataFrame:
    result = mapping.copy().reset_index(drop=True)
    is_test = result["driver_id"].isin(test_drivers)

    result["split"] = "train_val"
    result.loc[is_test, "split"] = "test"
    result["fold"] = -1

    development = result.loc[~is_test]

    splitter = StratifiedGroupKFold(
        n_splits=4,
        shuffle=True,
        random_state=10,
    )

    for fold, (_, validation_indices) in enumerate(
        splitter.split(
            X=development,
            y=development["sınıf"],
            groups=development["driver_id"],
        )
    ):
        result.loc[development.index[validation_indices], "fold"] = fold

    for column in ["driver_id", "önerilen çekim grubu"]:
        if (result.groupby(column)["fold"].nunique() > 1).any():
            raise ValueError(f"{column} farklı veri bölümlerine dağıldı.")

    return result

if __name__ == "__main__":
    mapping = pd.read_csv(
        "data/metadata/driver_mapping.csv",
        sep=";",
        encoding="utf-8-sig",
    )

    test_drivers = ["S03", "S12", "S16", "S19"]
    result = assign_folds(mapping, test_drivers)

    print("Sabit test sürücüleri:", test_drivers)

    summary = pd.crosstab(result["fold"], result["sınıf"])
    summary["video_sayısı"] = summary.sum(axis=1)
    summary["sürücü_sayısı"] = result.groupby("fold")["driver_id"].nunique()
    summary["uyku_hali_oranı (%)"] = (
        100 * summary["drowsiness"] / summary["video_sayısı"]
    ).round(2)

    print("\nFold -1: sabit test; fold 0–3: doğrulama grupları")
    print(summary.to_string())

    test = result[result["split"] == "test"]
    development = result[result["split"] == "train_val"]

    assert test["driver_id"].nunique() == 4
    assert development["driver_id"].nunique() == 15
    assert set(development["fold"]) == {0, 1, 2, 3}

    for fold in range(4):
        train = development[development["fold"] != fold]
        validation = development[development["fold"] == fold]

        for column in ["driver_id", "önerilen çekim grubu"]:
            train_groups = set(train[column])
            validation_groups = set(validation[column])
            test_groups = set(test[column])

            assert train_groups.isdisjoint(validation_groups)
            assert train_groups.isdisjoint(test_groups)
            assert validation_groups.isdisjoint(test_groups)

        print(
            f"\nTur {fold}: "
            f"eğitim={len(train)}, doğrulama={len(validation)}, test={len(test)}"
        )

    print(f"\nTest video oranı: %{100 * len(test) / len(result):.2f}")
    print("Sürücü ve çekim grubu ayrıklığı kontrolleri geçti.")

    output_path = "data/metadata/data_splits.csv"
    result.to_csv(output_path, sep=";", encoding="utf-8-sig", index=False)
    print("Veri ayrımı kaydedildi:", output_path)
