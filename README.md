# projet-mlops-accidents
# Projet MLOps — Prédiction de la gravité des accidents de la route (BAAC 2025)

Ce projet a pour objectif de prédire la gravité des accidents corporels de la circulation en France à partir des données ouvertes **BAAC 2025** (*Bulletin d'Analyse des Accidents Corporels de la Circulation*).  
Le problème est formulé en classification binaire :
- **`0`** : Indemne (`grav == 1`)
- **`1`** : Blessé ou tué (`grav in [2, 3, 4]`)

Projet réalisé en binôme (Emma Huguet & Safae Kabbaj) dans le cadre du cours de MLOps.

---

## Structure du dépôt

```text
projet-mlops-accidents/
├── data/
│   ├── raw/                  # Fichiers CSV bruts BAAC 2025 (non versionnés)
│   └── processed/            # Données nettoyées et split de test (générés)
├── jobs/
│   ├── 01_prepare_data.py    # Fusion, nettoyage et feature engineering
│   ├── 02_train_model.py     # Entraînement LogReg et HistGradientBoosting
│   └── 03_evaluate.py        # Évaluation, métriques et graphiques
├── models/                   # Modèles entraînés .joblib (non versionnés)
├── notebooks/
│   └── mlops_v2.ipynb        # Exploration, analyses et prototypage
├── reports/
│   ├── metrics.json          # Résultats chiffrés des deux modèles
│   ├── roc_comparison.png    # Comparaison des courbes ROC
│   └── feature_importance_hgb.png # Importance des variables (permutation)
├── .gitignore
├── requirements.txt
└── README.md
