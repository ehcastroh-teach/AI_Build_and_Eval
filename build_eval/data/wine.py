"""The homework scenarios' data: Corkscrew (wine) and Greenhouse (iris), both bundled with scikit-learn.

WHY: the lessons use Ames home sales. The homeworks repeat the same steps on a different dataset, so you can
see which ideas travel. Both datasets ship inside scikit-learn, so there is no download and no key.

- Corkscrew is a fictional wine shop. The numbers are real: 178 Italian wines from the UCI Wine data
  (Forina et al.), loaded with sklearn.datasets.load_wine.
- Greenhouse is a fictional plant nursery. The numbers are real: Fisher's 150 iris flowers (1936), loaded
  with sklearn.datasets.load_iris.

Only the shops and their assistants are made up. Columns get plain English names.
"""
from __future__ import annotations

CORKSCREW_BADGE = "real: UCI wine data bundled with scikit-learn (the shop Corkscrew is fictional)"
GREENHOUSE_BADGE = "real: Fisher iris data bundled with scikit-learn (the nursery Greenhouse is fictional)"

# scikit-learn's feature names -> plain English names a sophomore can read.
WINE_COLUMNS = {
    "alcohol": "alcohol_pct",
    "malic_acid": "malic_acid",
    "ash": "ash",
    "alcalinity_of_ash": "ash_alkalinity",
    "magnesium": "magnesium",
    "total_phenols": "total_phenols",
    "flavanoids": "flavanoids",
    "nonflavanoid_phenols": "nonflavanoid_phenols",
    "proanthocyanins": "proanthocyanins",
    "color_intensity": "color_intensity",
    "hue": "hue",
    "od280/od315_of_diluted_wines": "dilution_score",
    "proline": "proline",
}
CULTIVARS = {0: "A", 1: "B", 2: "C"}

IRIS_COLUMNS = {
    "sepal length (cm)": "sepal_length_cm",
    "sepal width (cm)": "sepal_width_cm",
    "petal length (cm)": "petal_length_cm",
    "petal width (cm)": "petal_width_cm",
}


def load_corkscrew():
    """178 wines as a DataFrame: wine_id (CK-001..), 13 chemistry columns, and cultivar (A, B or C)."""
    from sklearn.datasets import load_wine

    frame = load_wine(as_frame=True).frame.rename(columns=WINE_COLUMNS)
    frame["cultivar"] = frame.pop("target").map(CULTIVARS)
    frame.insert(0, "wine_id", [f"CK-{i + 1:03d}" for i in range(len(frame))])
    return frame


def load_greenhouse():
    """150 iris plants as a DataFrame: plant_id (GH-001..), four size columns in cm, and species."""
    from sklearn.datasets import load_iris

    bunch = load_iris(as_frame=True)
    frame = bunch.frame.rename(columns=IRIS_COLUMNS)
    names = list(bunch.target_names)
    frame["species"] = frame.pop("target").map(lambda code: names[int(code)])
    frame.insert(0, "plant_id", [f"GH-{i + 1:03d}" for i in range(len(frame))])
    return frame
