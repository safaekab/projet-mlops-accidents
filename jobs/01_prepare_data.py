import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def load_raw_data(raw_dir: Path):
    """Charge les 4 tables BAAC 2025 depuis le dossier raw_dir."""
    carac = pd.read_csv(raw_dir / "caract-2025.csv", sep=";", low_memory=False)
    lieux = pd.read_csv(raw_dir / "lieux-2025.csv", sep=";", low_memory=False)
    veh = pd.read_csv(raw_dir / "vehicules-2025.csv", sep=";", low_memory=False)
    usag = pd.read_csv(raw_dir / "usagers-2025.csv", sep=";", low_memory=False)
    return carac, lieux, veh, usag


def map_region(dep_series: pd.Series) -> pd.Series:
    """Regroupe les départements français en grandes régions."""
    dep = dep_series.astype(str).str.strip().str.zfill(2)
    region_map = {
        # Île-de-France
        "75": "IDF", "77": "IDF", "78": "IDF", "91": "IDF", "92": "IDF", "93": "IDF", "94": "IDF", "95": "IDF",
        # Hauts-de-France
        "02": "HDF", "59": "HDF", "60": "HDF", "62": "HDF", "80": "HDF",
        # Auvergne-Rhône-Alpes
        "01": "ARA", "03": "ARA", "07": "ARA", "15": "ARA", "26": "ARA", "38": "ARA",
        "42": "ARA", "43": "ARA", "63": "ARA", "69": "ARA", "73": "ARA", "74": "ARA",
        # Nouvelle-Aquitaine
        "16": "NAQ", "17": "NAQ", "19": "NAQ", "23": "NAQ", "24": "NAQ", "33": "NAQ",
        "40": "NAQ", "47": "NAQ", "64": "NAQ", "79": "NAQ", "86": "NAQ", "87": "NAQ",
        # Occitanie
        "09": "OCC", "11": "OCC", "12": "OCC", "30": "OCC", "31": "OCC", "32": "OCC",
        "34": "OCC", "46": "OCC", "48": "OCC", "65": "OCC", "66": "OCC", "81": "OCC", "82": "OCC",
        # Grand Est
        "08": "GES", "10": "GES", "51": "GES", "52": "GES", "54": "GES", "55": "GES",
        "57": "GES", "67": "GES", "68": "GES", "88": "GES",
        # Provence-Alpes-Côte d'Azur
        "04": "PAC", "05": "PAC", "06": "PAC", "13": "PAC", "83": "PAC", "84": "PAC",
        # Pays de la Loire
        "44": "PDL", "49": "PDL", "53": "PDL", "72": "PDL", "85": "PDL",
        # Bretagne
        "22": "BRE", "29": "BRE", "35": "BRE", "56": "BRE",
        # Normandie
        "14": "NOR", "27": "NOR", "50": "NOR", "61": "NOR", "76": "NOR",
        # Bourgogne-Franche-Comté
        "21": "BFC", "25": "BFC", "39": "BFC", "58": "BFC", "70": "BFC", "71": "BFC", "89": "BFC", "90": "BFC",
        # Centre-Val de Loire
        "18": "CVL", "28": "CVL", "36": "CVL", "37": "CVL", "41": "CVL", "45": "CVL",
        # Corse
        "2A": "COR", "2B": "COR",
    }
    return dep.map(region_map).fillna("DOM_TOM")


def clean_and_merge(carac, lieux, veh, usag) -> pd.DataFrame:
    """Fusionne les tables et applique le nettoyage / feature engineering."""
    # On garde uniquement les conducteurs (catu == 1)
    usag = usag[usag["catu"] == 1].copy()

    # Calcul de nb_secu (en excluant -1, 0, 8 et NaN)
    secu_cols = [c for c in ["secu1", "secu2", "secu3"] if c in usag.columns]
    for c in secu_cols:
        usag[c] = pd.to_numeric(usag[c], errors="coerce")
        usag[c] = usag[c].replace({-1: np.nan, 0: np.nan, 8: np.nan})
    usag["nb_secu"] = usag[secu_cols].notna().sum(axis=1)

    # Fusions
    df = usag.merge(veh, on=["Num_Acc", "id_vehicule", "num_veh"], how="inner")
    df = df.merge(carac, on="Num_Acc", how="inner")
    df = df.merge(lieux, on="Num_Acc", how="inner")

    # Cible binaire : 0 = indemne (grav == 1), 1 = blessé ou tué (grav in [2, 3, 4])
    df = df[df["grav"].isin([1, 2, 3, 4])].copy()
    df["grav"] = (df["grav"] != 1).astype(int)

    # Feature engineering : age, region, tranches_horaires
    df["age"] = pd.to_numeric(df["an"], errors="coerce") - pd.to_numeric(df["an_nais"], errors="coerce")
    df["region"] = map_region(df["dep"])

    heures = pd.to_numeric(df["hrmn"].astype(str).str.split(":").str[0], errors="coerce")
    df["tranches_horaires"] = pd.cut(
        heures,
        bins=[-1, 6, 12, 18, 24],
        labels=["nuit", "matin", "apres_midi", "soir"]
    ).astype(str)

    # Mapping corrigé de choc (codes 7, 8, 9 inclus)
    choc_map = {
        0: "aucun",
        1: "avant",
        2: "avant_droit",
        3: "avant_gauche",
        4: "arriere",
        5: "arriere_droit",
        6: "arriere_gauche",
        7: "cote_droit",
        8: "cote_gauche",
        9: "chocs_multiples",
    }
    df["choc"] = pd.to_numeric(df["choc"], errors="coerce").map(choc_map).fillna("inconnu")

    # Sélection des colonnes finales utilisées dans la modélisation
    final_cols = [
        "grav", "sexe", "trajet", "age", "catr", "circ", "nbv", "vma",
        "mois", "lum", "agg", "int", "col", "region", "tranches_horaires",
        "senc", "catv", "obsm", "choc", "manv", "motor", "nb_secu"
    ]
    df_clean = df[final_cols].dropna().reset_index(drop=True)
    return df_clean


def main():
    parser = argparse.ArgumentParser(description="Préparation des données BAAC 2025")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"), help="Dossier des CSV bruts")
    parser.add_argument("--output", type=Path, default=Path("data/processed/accidents_clean.csv"), help="Chemin du CSV de sortie")
    args = parser.parse_args()

    print(f"Chargement des données depuis {args.raw_dir}...")
    carac, lieux, veh, usag = load_raw_data(args.raw_dir)

    print("Nettoyage et fusion...")
    df_clean = clean_and_merge(carac, lieux, veh, usag)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    df_clean.to_csv(args.output, index=False)
    print(f"Données sauvegardées dans {args.output} ({len(df_clean)} lignes, {len(df_clean.columns)} colonnes).")


if __name__ == "__main__":
    main()
