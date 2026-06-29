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
