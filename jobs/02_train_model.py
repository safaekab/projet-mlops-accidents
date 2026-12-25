import argparse
from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Crée le prétraitement (StandardScaler + OneHotEncoder)."""
    num_cols = X.select_dtypes(include=["int64", "Int64", "float64"]).columns.tolist()
    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()

    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )


def main():
    parser = argparse.ArgumentParser(description="Entraînement des modèles de gravité d'accident")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/processed/accidents_clean.csv"),
        help="Chemin du CSV nettoyé",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path("models"),
        help="Dossier de sauvegarde des modèles",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Proportion du jeu de test",
    )
    args = parser.parse_args()

    print(f"Chargement des données depuis {args.input}...")
    df = pd.read_csv(args.input)

    X = df.drop(columns=["grav"])
    y = df["grav"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=42, stratify=y
    )

    preprocessor = build_preprocessor(X_train)

    # 1. Baseline : Régression Logistique
    print("Entraînement de la Régression Logistique...")
    logreg_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    logreg_pipeline.fit(X_train, y_train)

    # 2. Modèle avancé : HistGradientBoostingClassifier
    print("Entraînement du HistGradientBoostingClassifier...")
    hgb_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", HistGradientBoostingClassifier(random_state=42)),
        ]
    )
    hgb_pipeline.fit(X_train, y_train)

    # Sauvegarde des modèles et du split de test
    args.models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(logreg_pipeline, args.models_dir / "logreg_model.joblib")
    joblib.dump(hgb_pipeline, args.models_dir / "hgb_model.joblib")

    test_dir = args.input.parent
    X_test.to_csv(test_dir / "X_test.csv", index=False)
    y_test.to_csv(test_dir / "y_test.csv", index=False)

    print(f"Modèles sauvegardés dans {args.models_dir}/")
    print(f"Jeu de test sauvegardé dans {test_dir}/ ({len(X_test)} lignes).")


if __name__ == "__main__":
    main()
