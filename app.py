"""
Parkinson's Disease Vocal Biomarker Screening Tool
Rural Neurological Clinic Support Application

Dataset: Parkinson's Disease Dataset (UCI / Kaggle)
- File: parkinsons.csv
- Source: https://archive.ics.uci.edu/ml/datasets/parkinsons
- https://www.kaggle.com/datasets/vikasukani/parkinsons-disease-data-set
- 195 voice recordings, 31 subjects (23 PD, 8 healthy)
- status: 1 = Parkinson's, 0 = Healthy

Key Vocal Biomarkers:
- MDVP:Jitter(%) : Measure of variation in fundamental frequency
- MDVP:Shimmer : Measure of variation in amplitude
- HNR : Harmonics-to-Noise Ratio

Usage:
1. Place parkinsons.csv in same directory
2. Create .env with HF_API_KEY=hf_...
3. pip install -r requirements.txt
4. streamlit run app.py
"""

import os
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from dotenv import load_dotenv
import requests
import json
import time

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="Parkinson's Vocal Screening - Rural Clinic",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Constants
DATASET_PATH = "parkinsons.csv"
# Core vocal biomarkers as requested
VOCAL_FEATURES = [
    "MDVP:Jitter(%)",
    "MDVP:Shimmer",
    "HNR"
]

# Extended feature set option (commented - using core 3 for clinical simplicity)
# EXTENDED_VOCAL_FEATURES = [
#     "MDVP:Jitter(%)", "MDVP:Jitter(Abs)", "MDVP:RAP", "MDVP:PPQ", "Jitter:DDP",
#     "MDVP:Shimmer", "MDVP:Shimmer(dB)", "Shimmer:APQ3", "Shimmer:APQ5", "MDVP:APQ", "Shimmer:DDA",
#     "HNR", "NHR"
# ]

TARGET_COL = "status"

# Clinical reference ranges (from dataset analysis)
FEATURE_RANGES = {
    "MDVP:Jitter(%)": {"min": 0.0010, "max": 0.0350, "default": 0.0060, "healthy_median": 0.0033, "pd_median": 0.0062, "help": "Frequency variation – PD typically >0.006%"},
    "MDVP:Shimmer": {"min": 0.0090, "max": 0.1200, "default": 0.0300, "healthy_median": 0.017, "pd_median": 0.034, "help": "Amplitude variation – PD typically >0.03"},
    "HNR": {"min": 8.0, "max": 34.0, "default": 21.5, "healthy_median": 25.2, "pd_median": 20.7, "help": "Harmonics-to-noise ratio – PD typically <21 dB"}
}

