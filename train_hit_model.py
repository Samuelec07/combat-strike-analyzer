from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

NUMERIC_FEATURES = ["speed_norm", "approach_norm", "d_guard_norm", "d_target_norm"]


def read_clean_csv(csv_path: str) -> pd.DataFrame:

    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV-Datei nicht gefunden: {path}")

    raw_text = path.read_text(encoding="utf-8-sig", errors="replace").strip()
    if not raw_text:
        raise ValueError(
            f"Die Datei '{path}' ist leer. Bitte füge Kopfzeile und Daten hinzu, z. B.:\n"
            "time_sec,attacker,label\n4.2,A,CLEAN_HIT"
        )

    first_line = raw_text.splitlines()[0]
    sep = ";" if (";" in first_line and "," not in first_line) else ","

    df = pd.read_csv(path, sep=sep, encoding="utf-8-sig")
    df.columns = [str(c).strip().lstrip("\ufeff") for c in df.columns]
    return df


def build_window_features(
    features_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    window_sec: float = 0.25,
) -> pd.DataFrame:

    rows = []

    for idx, lbl_row in labels_df.iterrows():
        t_center = float(lbl_row["time_sec"])
        label = str(lbl_row["label"]).strip()
        attacker_filter = None
        if (
            "attacker" in lbl_row
            and pd.notna(lbl_row["attacker"])
            and str(lbl_row["attacker"]).strip() != ""
        ):
            attacker_filter = str(lbl_row["attacker"]).strip().upper()

        sub = features_df[
            (features_df["time_sec"] >= t_center - window_sec)
            & (features_df["time_sec"] <= t_center + window_sec)
        ]

        if attacker_filter is not None and "attacker" in sub.columns:
            att_series = sub["attacker"].astype(str).str.strip().str.upper()
            sub_att = sub[att_series == attacker_filter]
            if not sub_att.empty:
                sub = sub_att

        if sub.empty:
            print(
                f"Warnung: Keine Feature-Zeilen nahe time_sec={t_center} "
                f"(Zeile {idx}) gefunden -> übersprungen."
            )
            continue

        feat_dict = {
            "time_sec": t_center,
            "n_frames_in_win": int(len(sub)),
            "speed_max": float(sub["speed_norm"].max()),
            "speed_mean": float(sub["speed_norm"].mean()),
            "approach_max": float(sub["approach_norm"].max()),
            "d_guard_min": float(sub["d_guard_norm"].min()),
            "d_guard_mean": float(sub["d_guard_norm"].mean()),
            "d_target_min": float(sub["d_target_norm"].min()),
            "d_target_mean": float(sub["d_target_norm"].mean()),
            "guard_minus_target_min": float(
                sub["d_guard_norm"].min() - sub["d_target_norm"].min()
            ),
            "label": label,
        }
        rows.append(feat_dict)

    return pd.DataFrame(rows)


def train_and_save_model(
    features_csv: str,
    labels_csv: str,
    model_out: str = "models/hit_classifier.joblib",
    dataset_out: str = "data/training_windows.csv",
    window_sec: float = 0.25,
):
    features_df = read_clean_csv(features_csv)
    labels_df = read_clean_csv(labels_csv)

    required_feat_cols = ["time_sec"] + NUMERIC_FEATURES
    missing_feat = [c for c in required_feat_cols if c not in features_df.columns]
    if missing_feat:
        raise ValueError(
            f"In {features_csv} fehlen Spalten: {missing_feat}. "
            f"Gefunden: {list(features_df.columns)}"
        )

    missing_lbl = [c for c in ["time_sec", "label"] if c not in labels_df.columns]
    if missing_lbl:
        raise ValueError(
            f"In {labels_csv} fehlen Spalten: {missing_lbl}. "
            f"Gefunden: {list(labels_df.columns)}. "
            "Bitte als erste Zeile 'time_sec,attacker,label' verwenden."
        )

    for col in NUMERIC_FEATURES + ["time_sec"]:
        features_df[col] = pd.to_numeric(features_df[col], errors="coerce")
    features_df = features_df.dropna(subset=required_feat_cols).copy()

    labels_df["time_sec"] = pd.to_numeric(labels_df["time_sec"], errors="coerce")
    labels_df["label"] = labels_df["label"].astype(str).str.strip()
    labels_df = labels_df.dropna(subset=["time_sec", "label"])
    labels_df = labels_df[labels_df["label"] != ""].copy()

    dataset_df = build_window_features(features_df, labels_df, window_sec=window_sec)
    if len(dataset_df) < 12:
        raise ValueError(
            f"Zu wenige gültige Trainingsbeispiele ({len(dataset_df)}). "
            "Bitte mindestens ca. 15–30 passende Zeitstempel in labels.csv eintragen."
        )

    Path(dataset_out).parent.mkdir(parents=True, exist_ok=True)
    dataset_df.to_csv(dataset_out, index=False)
    print(f"Aggregierter Trainingsdatensatz gespeichert: {dataset_out} ({len(dataset_df)} Zeilen)")

    feature_cols = [
        "n_frames_in_win",
        "speed_max",
        "speed_mean",
        "approach_max",
        "d_guard_min",
        "d_guard_mean",
        "d_target_min",
        "d_target_mean",
        "guard_minus_target_min",
    ]

    X = dataset_df[feature_cols]
    y = dataset_df["label"]

    class_counts = y.value_counts()
    can_stratify = class_counts.min() >= 2 and len(dataset_df) >= 20

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y if can_stratify else None,
    )

    clf = RandomForestClassifier(
        n_estimators=250,
        max_depth=10,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    print("\n--- Klassifikationsbericht (Test-Split) ---")
    print(classification_report(y_test, y_pred, zero_division=0))
    print("--- Confusion Matrix ---")
    print(confusion_matrix(y_test, y_pred))

    final_clf = RandomForestClassifier(
        n_estimators=250,
        max_depth=10,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
    )
    final_clf.fit(X, y)

    Path(model_out).parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": final_clf,
        "features": feature_cols,
        "window_sec": window_sec,
        "classes": list(final_clf.classes_),
    }
    joblib.dump(bundle, model_out)
    print(f"\nTrainiertes Modell gespeichert unter: {model_out}")


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent
    train_and_save_model(
        features_csv=str(base_dir / "hit_features.csv"),
        labels_csv=str(base_dir / "labels.csv"),
        model_out=str(base_dir / "models" / "hit_classifier.joblib"),
        dataset_out=str(base_dir / "data" / "training_windows.csv"),
        window_sec=0.25,
    )