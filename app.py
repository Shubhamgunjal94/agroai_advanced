
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"

if not SRC_DIR.is_dir():
    raise FileNotFoundError(f"src folder not found: {SRC_DIR}")

if not (SRC_DIR / "model_utils.py").is_file():
    raise FileNotFoundError("model_utils.py is missing inside src folder")

if not (SRC_DIR / "weather.py").is_file():
    raise FileNotFoundError("weather.py is missing inside src folder")

sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(SRC_DIR))

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
from PIL import Image

from model_utils import ensure_models, MODELS, DATA
from weather import get_weather
