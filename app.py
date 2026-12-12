import sys
from pathlib import Path

ROOT_DIR = Path(_file_).resolve().parent
SRC_DIR = ROOT_DIR / "src"

if not SRC_DIR.is_dir():
    raise FileNotFoundError(f"src folder not found: {SRC_DIR}")

if not (SRC_DIR / "model_utils.py").is_file():
    raise FileNotFoundError("model_utils.py is missing inside src folder")

sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(ROOT_DIR))

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
from PIL import Image

from model_utils import ensure_models, MODELS, DATA
from weather import get_weather

st.set_page_config(page_title="AgroAI | Smart Agriculture",page_icon="🌱",layout="wide")
st.markdown("""<style>
.stApp{background:#f5f8f3}.block-container{padding-top:1.4rem}
div[data-testid="stMetric"]{background:white;border:1px solid #e2eadf;padding:12px;border-radius:12px}
section[data-testid="stSidebar"]{background:#edf4e9}
</style>""",unsafe_allow_html=True)

@st.cache_resource
def load_models():
    ensure_models()
    return joblib.load(MODELS/"crop_model.joblib"),joblib.load(MODELS/"yield_model.joblib")

crop_model,yield_bundle=load_models()
yield_model=yield_bundle["model"]
yield_columns=yield_bundle["columns"]
yield_crops=yield_bundle["crops"]

st.title("🌱 AgroAI")
st.caption("Advanced Smart Agriculture Decision Support System")
st.write("Data-driven tools for crop selection, plant health learning, nutrient planning, yield estimation and weather awareness.")

with st.sidebar:
    st.title("🌾 AgroAI Menu")
    page=st.radio("Select module",["Dashboard","Crop Recommendation","Plant Disease Detection","Fertilizer Recommendation","Crop Yield Prediction","Weather Insights","About & Limitations"])
    st.markdown("---")
    st.caption("Academic prototype • Verify field decisions with local agricultural experts and soil testing.")

if page=="Dashboard":
    st.subheader("Agriculture intelligence dashboard")
    a,b,c=st.columns(3)
    a.metric("Modules","5")
    b.metric("Tabular ML","2 trained models")
    c.metric("Weather","Live API")
    st.markdown("### Explore modules")
    cards=[
        ("🌾 Crop recommendation","Predict suitable crop classes from soil and climate inputs."),
        ("🍃 Plant disease detection","Upload a leaf image; use a trained CNN when installed."),
        ("🧪 Fertilizer recommendation","Review nutrient gaps and general crop-specific guidance."),
        ("📈 Crop yield prediction","Estimate yield per hectare from demo-trained regression."),
        ("🌦️ Weather insights","View current conditions and a five-day forecast.")
    ]
    for title,desc in cards:
        st.info(f"**{title}** — {desc}")
    st.warning("The included tabular datasets are synthetic demonstration data. Predictions are for software demonstration, not real farm decisions.")

elif page=="Crop Recommendation":
    st.subheader("🌾 Crop recommendation")
    st.write("Enter soil and climate measurements. The model returns its most likely crop classes.")
    x1,x2,x3=st.columns(3)
    with x1: N=st.number_input("Nitrogen (N)",0.0,200.0,80.0)
    with x2: P=st.number_input("Phosphorus (P)",0.0,200.0,40.0)
    with x3: K=st.number_input("Potassium (K)",0.0,250.0,40.0)
    x1,x2,x3=st.columns(3)
    with x1: temp=st.number_input("Temperature °C",-5.0,55.0,26.0)
    with x2: humidity=st.number_input("Humidity %",0.0,100.0,75.0)
    with x3: ph=st.number_input("Soil pH",0.0,14.0,6.5)
    rain=st.number_input("Rainfall (mm)",0.0,3000.0,100.0)
    if st.button("Recommend crops",type="primary"):
        row=pd.DataFrame([[N,P,K,temp,humidity,ph,rain]],columns=["N","P","K","temperature","humidity","ph","rainfall"])
        probs=crop_model.predict_proba(row)[0]
        names=crop_model.classes_
        order=np.argsort(probs)[::-1][:3]
        st.success(f"Top model suggestion: **{names[order[0]].title()}**")
        out=pd.DataFrame({"Crop":[names[i].title() for i in order],"Model score":[round(float(probs[i])*100,1) for i in order]})
        st.dataframe(out,use_container_width=True)
        st.caption("Model scores are not calibrated probabilities of farm success. Check season, local variety, irrigation, soil test and market conditions.")

elif page=="Plant Disease Detection":
    st.subheader("🍃 Plant disease image screening")
    st.write("Upload a clear leaf photo. A trained TensorFlow model is required for classification.")
    uploaded=st.file_uploader("Choose leaf image",type=["jpg","jpeg","png"])
    if uploaded:
        img=Image.open(uploaded).convert("RGB")
        st.image(img,caption="Uploaded leaf image",width=350)
        model_path=MODELS/"plant_disease.keras"
        labels_path=MODELS/"disease_labels.json"
        if model_path.exists() and labels_path.exists():
            try:
                import tensorflow as tf, json
                model=tf.keras.models.load_model(model_path)
                arr=np.array(img.resize((224,224)),dtype=np.float32)
                arr=tf.keras.applications.mobilenet_v2.preprocess_input(arr)
                pred=model.predict(np.expand_dims(arr,0),verbose=0)[0]
                labels=json.loads(labels_path.read_text())
                idx=int(np.argmax(pred))
                st.success(f"Model prediction: **{labels[idx]}** ({pred[idx]*100:.1f}% model score)")
                st.warning("This is an educational image-screening result, not a confirmed diagnosis. Field conditions may differ from the training images.")
            except Exception as e:
                st.error(f"Could not load the disease model: {e}")
        else:
            st.warning("Disease model is not trained yet. See docs/DISEASE_MODEL_SETUP.md to download PlantVillage and train the CNN.")
    else:
        st.info("PlantVillage training images are not bundled in this ZIP. The app is ready for the optional training step.")

elif page=="Fertilizer Recommendation":
    st.subheader("🧪 Fertilizer and nutrient guidance")
    st.write("This module compares entered NPK levels with broad crop reference bands and gives general guidance.")
    crop_list=["rice","wheat","maize","cotton","sugarcane","soybean","groundnut"]
    crop=st.selectbox("Crop",crop_list)
    n=st.number_input("Soil nitrogen (N)",0.0,300.0,40.0)
    p=st.number_input("Soil phosphorus (P)",0.0,300.0,30.0)
    k=st.number_input("Soil potassium (K)",0.0,300.0,30.0)
    if st.button("Analyze nutrients",type="primary"):
        ref=pd.read_csv(DATA/"fertilizer_reference.csv").set_index("crop").loc[crop]
        def band(v):
            return "low" if v<35 else ("medium" if v<75 else "high")
        actual={"N":band(n),"P":band(p),"K":band(k)}
        expected={"N":ref["N_reference"],"P":ref["P_reference"],"K":ref["K_reference"]}
        result=pd.DataFrame([{"Nutrient":key,"Entered band":actual[key],"Reference band":expected[key],
                              "Review": "Below reference" if actual[key]=="low" and expected[key]!="low" else "Compare with soil test"} for key in actual])
        st.dataframe(result,use_container_width=True)
        st.info(ref["general_guidance"])
        st.warning("This is general educational guidance, not a fertilizer dose prescription. Actual rates depend on laboratory soil tests, crop stage, local recommendations and product labels.")

elif page=="Crop Yield Prediction":
    st.subheader("📈 Crop yield estimation")
    crop=st.selectbox("Crop",yield_crops)
    area=st.number_input("Farm area (hectares)",0.01,100000.0,2.0)
    rain=st.number_input("Annual rainfall (mm)",0.0,5000.0,900.0)
    temp=st.number_input("Average temperature (°C)",-5.0,50.0,27.0)
    soil=st.slider("Relative soil productivity index (demo input)",0.5,1.5,1.0,0.05)
    if st.button("Estimate yield",type="primary"):
        row=pd.DataFrame(0.0,index=[0],columns=yield_columns)
        for col,val in [("area_hectares",area),("annual_rainfall_mm",rain),("avg_temperature_c",temp),("soil_index",soil)]:
            if col in row: row.loc[0,col]=val
        cropcol="crop_"+crop
        if cropcol in row: row.loc[0,cropcol]=1.0
        per_ha=float(yield_model.predict(row)[0])
        total=max(0,per_ha*area)
        m1,m2=st.columns(2)
        m1.metric("Estimated yield per hectare",f"{per_ha:.2f} tonnes/ha")
        m2.metric("Estimated total production",f"{total:.2f} tonnes")
        st.caption("The model is trained on synthetic demonstration data. Do not use its numerical estimates for financial or planting decisions.")

elif page=="Weather Insights":
    st.subheader("🌦️ Weather insights")
    city=st.text_input("Enter city or town",value="Pune")
    if st.button("Get weather",type="primary"):
        try:
            place,data=get_weather(city)
            current=data["current"]
            st.write(f"**Location:** {place['name']}, {place.get('admin1','')}, {place.get('country','')}")
            m1,m2,m3,m4=st.columns(4)
            m1.metric("Temperature",f"{current['temperature_2m']} °C")
            m2.metric("Humidity",f"{current['relative_humidity_2m']} %")
            m3.metric("Precipitation",f"{current['precipitation']} mm")
            m4.metric("Wind speed",f"{current['wind_speed_10m']} km/h")
            daily=data["daily"]
            forecast=pd.DataFrame({"Date":daily["time"],"Max °C":daily["temperature_2m_max"],"Min °C":daily["temperature_2m_min"],"Rain mm":daily["precipitation_sum"]})
            st.dataframe(forecast,use_container_width=True)
            st.plotly_chart(px.bar(forecast,x="Date",y="Rain mm",title="Five-day precipitation forecast"),use_container_width=True)
            st.caption("Weather data is provided by Open-Meteo. Forecasts are not a substitute for official local weather warnings.")
        except Exception as e:
            st.error(f"Weather lookup failed: {e}. Check your internet connection and location spelling.")

elif page=="About & Limitations":
    st.subheader("About AgroAI")
    st.write("AgroAI is an academic decision-support prototype combining tabular machine learning, optional image classification and live weather data.")
    st.markdown("### Model and data notes")
    st.markdown("""
    - Crop and yield demo datasets are synthetic and generated for software testing.
    - Fertilizer guidance uses broad reference bands, not laboratory-calibrated recommendations.
    - Plant disease classification requires separate PlantVillage data and CNN training.
    - Weather requires internet access.
    - Validate models on independent, representative local data before drawing research conclusions.
    """)
    st.markdown("### Evaluation")
    metrics={"Module":"Crop classifier","Evaluation":"Hold-out accuracy"}
    st.write("Run `python training/train_tabular.py` to retrain models and print evaluation metrics.")
