# AgroAI — Advanced Smart Agriculture Web Application

A Streamlit academic prototype with five modules:
1. Crop recommendation (Random Forest classifier)
2. Plant disease image screening (optional MobileNetV2 transfer-learning CNN)
3. Fertilizer guidance (transparent rule/reference-based nutrient comparison)
4. Crop yield estimation (Random Forest regressor)
5. Weather insights (Open-Meteo geocoding and forecast API)

## Quick start (Windows)
1. Install Python 3.10 or newer.
2. Extract the ZIP.
3. Open a terminal in the `AgroAI_Advanced` folder.
4. Create environment: `python -m venv venv`
5. Activate: `venv\\Scripts\\activate`
6. Install: `pip install -r requirements.txt`
7. Start: `streamlit run app.py`
8. Browser opens at `http://localhost:8501`.

On macOS/Linux use:
`python3 -m venv venv`
`source venv/bin/activate`
`pip install -r requirements.txt`
`streamlit run app.py`

The first app launch trains the two tabular demo models and stores them in `models/`. You can retrain manually:
`python training/train_tabular.py`

## Included datasets
- `data/demo/crop_recommendation_demo.csv`
- `data/demo/yield_demo.csv`
- `data/demo/fertilizer_reference.csv`

Crop and yield demo data are SYNTHETIC, created only to make the project runnable immediately. They must not be described as measured farm observations or used for real-world agronomic decisions. Replace with properly sourced, documented data for academic evaluation.

## Optional disease model
Follow `docs/DISEASE_MODEL_SETUP.md`. PlantVillage data and TensorFlow are not included in the default lightweight install.

## Weather
Weather module uses Open-Meteo public APIs and needs internet. If offline, all other modules continue to work.

## Project structure
See `docs/PROJECT_ROADMAP.md`.

## Limitations and responsible use
AgroAI is an educational prototype, not a certified agricultural advisory service. Crop/fertilizer decisions depend on local season, soil laboratory results, cultivar, irrigation, pest pressure and local extension guidance. Image classifications are not confirmed diagnoses. Yield estimates are demo-only until trained and validated on representative real data.
