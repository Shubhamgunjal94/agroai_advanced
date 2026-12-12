from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "demo"
MODELS = ROOT / "models"
MODELS.mkdir(exist_ok=True)

def train_tabular_models():
    crop = pd.read_csv(DATA / "crop_recommendation_demo.csv")
    X = crop[["N","P","K","temperature","humidity","ph","rainfall"]]
    y = crop["label"]
    Xtr, Xte, ytr, yte = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
    clf = RandomForestClassifier(n_estimators=250, random_state=42, class_weight="balanced")
    clf.fit(Xtr,ytr)
    acc = accuracy_score(yte,clf.predict(Xte))
    joblib.dump(clf, MODELS/"crop_model.joblib")

    yd = pd.read_csv(DATA/"yield_demo.csv")
    features = ["crop","area_hectares","annual_rainfall_mm","avg_temperature_c","soil_index"]
    Xy = pd.get_dummies(yd[features], columns=["crop"])
    feature_columns = list(Xy.columns)
    Xtr, Xte, ytr, yte = train_test_split(Xy,yd["yield_tonnes_per_hectare"],test_size=0.2,random_state=42)
    reg = RandomForestRegressor(n_estimators=250, random_state=42, min_samples_leaf=2)
    reg.fit(Xtr,ytr)
    pred=reg.predict(Xte)
    joblib.dump({"model":reg,"columns":feature_columns,"crops":sorted(yd["crop"].unique())}, MODELS/"yield_model.joblib")
    return {"crop_accuracy":acc,"yield_mae":mean_absolute_error(yte,pred),"yield_r2":r2_score(yte,pred)}

def ensure_models():
    if not (MODELS/"crop_model.joblib").exists() or not (MODELS/"yield_model.joblib").exists():
        return train_tabular_models()
    return None
