import argparse
import json
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)


def evaluate_model(model, X_test: pd.DataFrame, y_test: pd.Series, name: str) -> dict:
    """Calcule les métriques principales d'un modèle."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    print(f"\n=== Rapport de classification ({name}) ===")
    print(classification_report(y_test, y_pred, target_names=["Indemne (0)", "Blessé ou tué (1)"]))

    auc = float(roc_auc_score(y_test, y_proba))
    acc = float(accuracy_score(y_test, y_pred))
    f1_macro = float(f1_score(y_test, y_pred, average="macro"))
    cm = confusion_matrix(y_test, y_pred).tolist()

    print(f"ROC-AUC : {auc:.4f} | Accuracy : {acc:.4f} | F1 macro : {f1_macro:.4f}")

    return {
        "name": name,
        "roc_auc": round(auc, 4),
        "accuracy": round(acc, 4),
        "f1_macro": round(f1_macro, 4),
        "confusion_matrix": cm,
    }


def save_roc_curve(logreg_model, hgb_model, X_test, y_test, out_path: Path):
    """Sauvegarde la comparaison des courbes ROC."""
    y_proba_lr = logreg_model.predict_proba(X_test)[:, 1]
    y_proba_hgb = hgb_model.predict_proba(X_test)[:, 1]

    fpr_lr, tpr_lr, _ = roc_curve(y_test, y_proba_lr)
    fpr_hgb, tpr_hgb, _ = roc_curve(y_test, y_proba_hgb)

    auc_lr = roc_auc_score(y_test, y_proba_lr)
    auc_hgb = roc_auc_score(y_test, y_proba_hgb)

    plt.figure(figsize=(7, 5))
    plt.plot(fpr_lr, tpr_lr, label=f"Régression Logistique (AUC = {auc_lr:.4f})")
    plt.plot(fpr_hgb, tpr_hgb, label=f"HistGradientBoosting (AUC = {auc_hgb:.4f})")
    plt.plot([0, 1], [0, 1], "k--", label="Modèle aléatoire (AUC = 0.50)")
    plt.xlabel("Taux de faux positifs (FPR)")
    plt.ylabel("Taux de vrais positifs (TPR)")
    plt.title("Comparaison des courbes ROC")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def save_feature_importance(hgb_model, X_test, y_test, out_path: Path):
    """Calcule et sauvegarde l'importance des variables par permutation."""
    perm = permutation_importance(
        hgb_model,
        X_test,
        y_test,
        n_repeats=5,
        random_state=42,
        scoring="roc_auc",
        n_jobs=-1,
    )

    importances = pd.DataFrame({
        "variable": X_test.columns,
        "importance_moy": perm.importances_mean,
        "ecart_type": perm.importances_std,
    }).sort_values("importance_moy", ascending=True)

    plt.figure(figsize=(8, 7))
    plt.barh(
        importances["variable"],
        importances["importance_moy"],
        xerr=importances["ecart_type"],
        color="steelblue",
        alpha=0.85,
    )
    plt.xlabel("Baisse moyenne du ROC-AUC après permutation")
    plt.title("Importance des variables - HistGradientBoosting")
    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

    print("\n=== Top 10 des variables les plus importantes (HistGradientBoosting) ===")
    print(importances.sort_values("importance_moy", ascending=False).head(10).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description="Évaluation et génération des graphiques")
    parser.add_argument("--models-dir", type=Path, default=Path("models"), help="Dossier des modèles")
    parser.add_argument("--test-dir", type=Path, default=Path("data/processed"), help="Dossier de X_test/y_test")
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"), help="Dossier de sortie des rapports")
    args = parser.parse_args()

    print("Chargement des modèles et du jeu de test...")
    logreg_model = joblib.load(args.models_dir / "logreg_model.joblib")
    hgb_model = joblib.load(args.models_dir / "hgb_model.joblib")
    X_test = pd.read_csv(args.test_dir / "X_test.csv")
    y_test = pd.read_csv(args.test_dir / "y_test.csv").squeeze()

    metrics = {
        "logistic_regression": evaluate_model(logreg_model, X_test, y_test, "Régression Logistique"),
        "hist_gradient_boosting": evaluate_model(hgb_model, X_test, y_test, "HistGradientBoosting"),
    }

    args.reports_dir.mkdir(parents=True, exist_ok=True)
    with open(args.reports_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    save_roc_curve(logreg_model, hgb_model, X_test, y_test, args.reports_dir / "roc_comparison.png")
    save_feature_importance(hgb_model, X_test, y_test, args.reports_dir / "feature_importance_hgb.png")

    print(f"\nÉvaluation terminée. Résultats sauvegardés dans {args.reports_dir}/")


if __name__ == "__main__":
    main()
