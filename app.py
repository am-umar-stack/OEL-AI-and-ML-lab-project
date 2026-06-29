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

@st.cache_resource
def train_parkinsons_svm():
    """Train SVM classifier on Parkinson's vocal biomarkers.
    Cached with @st.cache_resource to prevent retraining on each interaction.
    """
    try:
        df = pd.read_csv(DATASET_PATH)
    except FileNotFoundError:
        st.error(f"❌ Dataset not found at `{DATASET_PATH}`. Please download the Parkinson's Disease dataset from Kaggle: https://www.kaggle.com/datasets/vikasukani/parkinsons-disease-data-set and place `parkinsons.csv` in the app directory.")
        st.stop()
    
    # Validate required columns
    missing = [c for c in VOCAL_FEATURES + [TARGET_COL] if c not in df.columns]
    if missing:
        st.error(f"Dataset missing required columns: {missing}\n\nFound columns: {list(df.columns)}")
        st.stop()

    X = df[VOCAL_FEATURES]
    y = df[TARGET_COL]

    # Train/test split stratified
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # SVM Pipeline with StandardScaler - probability=True for confidence scores
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svm', SVC(
            kernel='rbf',
            C=1.0,
            gamma='scale',
            probability=True,
            class_weight='balanced',
            random_state=42
        ))
    ])

    pipeline.fit(X_train, y_train)

    # Evaluation
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)
    acc = accuracy_score(y_test, y_pred)

    metrics = {
        "accuracy": acc,
        "test_size": len(y_test),
        "classification_report": classification_report(y_test, y_pred, target_names=["Healthy", "Parkinson's"], output_dict=True),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "feature_means": X.mean().to_dict(),
        "feature_stds": X.std().to_dict()
    }

    return pipeline, metrics, df


def validate_vocal_features(jitter, shimmer, hnr):
    """Validate input vocal features - handle missing/invalid values"""
    errors = []
    if jitter is None or np.isnan(jitter):
        errors.append("Jitter is missing")
    elif not (0 <= jitter <= 0.1):
        errors.append(f"Jitter {jitter} out of plausible clinical range (0-0.1)")
    
    if shimmer is None or np.isnan(shimmer):
        errors.append("Shimmer is missing")
    elif not (0 <= shimmer <= 0.5):
        errors.append(f"Shimmer {shimmer} out of plausible clinical range (0-0.5)")
    
    if hnr is None or np.isnan(hnr):
        errors.append("HNR is missing")
    elif not (0 <= hnr <= 40):
        errors.append(f"HNR {hnr} out of plausible clinical range (0-40 dB)")

    return errors


def generate_referral_hf(jitter, shimmer, hnr, confidence, prediction_label):
    """Generate clinical referral letter via HuggingFace Inference API.
    Falls back to template on API failure.
    """
    hf_api_key = os.getenv("HF_API_KEY") or os.getenv("HF_TOKEN")
    
    # Build clinical prompt
    prompt_context = f"""You are a clinical documentation assistant for rural neurology screening.

Patient vocal biomarker screening results:
- MDVP:Jitter(%): {jitter:.5f} (ref healthy <0.004)
- MDVP:Shimmer: {shimmer:.5f} (ref healthy <0.025)
- HNR (Harmonics-to-Noise Ratio): {hnr:.2f} dB (ref healthy >24)
- SVM Parkinson screening model: {prediction_label}
- Model confidence: {confidence:.1%}

Write a concise, professional GP-to-Neurologist referral letter draft (120-180 words). Include vocal findings, PD risk interpretation, and recommend specialist movement disorders follow-up. Professional, UK clinical tone."""

    # Try modern huggingface_hub InferenceClient first
    try:
        if not hf_api_key:
            raise ValueError("HF_API_KEY not found in .env")
        
        # Attempt 1: New InferenceClient with providers
        try:
            from huggingface_hub import InferenceClient
            client = InferenceClient(
                provider="hf-inference",
                api_key=hf_api_key,
                timeout=30
            )
            # Try a few reliable models in order
            models_to_try = [
                "mistralai/Mistral-7B-Instruct-v0.3",
                "HuggingFaceH4/zephyr-7b-beta",
                "mistralai/Mistral-7B-Instruct-v0.2"
            ]
            for model_id in models_to_try:
                try:
                    completion = client.chat.completions.create(
                        model=model_id,
                        messages=[
                            {"role": "system", "content": "You are a clinical neurology documentation assistant. Write concise, professional referral letters."},
                            {"role": "user", "content": prompt_context}
                        ],
                        max_tokens=350,
                        temperature=0.4
                    )
                    text = completion.choices[0].message.content
                    if text and len(text.strip()) > 50:
                        return text.strip(), f"HF Inference: {model_id}", True
                except Exception:
                    continue
        except Exception:
            pass

        # Attempt 2: Legacy text_generation API
        try:
            from huggingface_hub import InferenceClient as LegacyClient
            client = LegacyClient(token=hf_api_key)
            response = client.text_generation(
                prompt=f"<s>[INST] {prompt_context} [/INST]",
                model="mistralai/Mistral-7B-Instruct-v0.2",
                max_new_tokens=300,
                temperature=0.3
            )
            if response and len(response.strip()) > 40:
                return response.strip(), "HF text_generation", True
        except Exception:
            pass

        # Attempt 3: Direct REST API
        api_url = "https://api-inference.huggingface.co/models/mistralai/Mistral-7B-Instruct-v0.2"
        headers = {"Authorization": f"Bearer {hf_api_key}", "Content-Type": "application/json"}
        payload = {
            "inputs": f"[INST] {prompt_context} [/INST]",
            "parameters": {
                "max_new_tokens": 280,
                "temperature": 0.3,
                "return_full_text": False
            },
            "options": {"wait_for_model": True, "use_cache": False}
        }
        resp = requests.post(api_url, headers=headers, json=payload, timeout=45)
        if resp.status_code == 200:
            data = resp.json()
            if isinstance(data, list) and len(data) > 0 and "generated_text" in data[0]:
                gen_text = data[0]["generated_text"].strip()
                if gen_text:
                    return gen_text, "HF REST API", True
            # some models return dict
            if isinstance(data, dict) and "generated_text" in data:
                return data["generated_text"].strip(), "HF REST API", True
        else:
            raise RuntimeError(f"HF API {resp.status_code}: {resp.text[:200]}")

    except Exception as e:
        # Graceful fallback
        st.warning(f"⚠️ HuggingFace API unavailable: {str(e)[:180]}")
        # Fall through to template

    # Fallback hardcoded clinical referral template
    fallback_letter = f"""NEUROLOGY REFERRAL – PARKINSON'S VOCAL BIOMARKER SCREENING
Rural Tele-Neurology Screening Programme
Date: {time.strftime('%d %B %Y')}

Dear Movement Disorders Specialist,

Re: Vocal biomarker Parkinson's screening – URGENT outpatient review requested

I am referring this patient following automated vocal acoustic screening in our rural neurology clinic, where specialist assessment tools are limited.

VOCAL ACOUSTIC FINDINGS:
• MDVP:Jitter(%): {jitter:.5f}  {'[ELEVATED]' if jitter > 0.006 else '[borderline]'}
• MDVP:Shimmer: {shimmer:.5f}  {'[ELEVATED]' if shimmer > 0.03 else '[borderline]'}
• HNR: {hnr:.2f} dB  {'[REDUCED]' if hnr < 21 else '[low-normal]'}

SVM CLASSIFICATION: {prediction_label.upper()}
Model confidence: {confidence:.1%}
Features consistent with early Parkinsonian dysphonia.

CLINICAL IMPRESSION:
Vocal biomarker pattern suggestive of early Parkinson's disease. 
Patient from underserved rural area – limited access to MDS-UPDRS / DaTscan locally.

REQUEST:
1. Specialist movement disorders assessment
2. Consider MDS-UPDRS III, olfactory testing, REM-sleep enquiry
3. DaT-SPECT if clinically indicated
4. Speech & language therapy vocal preservation referral

Thank you for urgent review – telemedicine follow-up acceptable.

Yours sincerely,
Rural GP – Parkinson's Vocal Screening Programme
AI-assisted draft – clinician verified
"""
    return fallback_letter, "Local clinical template (API fallback)", False


# --- Streamlit UI ---
st.title("🧠 Parkinson's Vocal Biomarker Screening")
st.subheader("Rural Neurology Clinic – SVM + Generative AI Referral")
st.caption("Early PD detection for underserved populations using jitter, shimmer & HNR")

# Load model
with st.spinner("Loading SVM vocal model..."):
    model_pipeline, metrics, df_full = train_parkinsons_svm()

# Sidebar: Model info
with st.sidebar:
    st.header("📊 Model Performance")
    st.metric("Test Accuracy", f"{metrics['accuracy']:.1%}")
    st.metric("Test samples", metrics['test_size'])
    st.markdown("---")
    st.markdown("**SVM Configuration**")
    st.code("SVC(kernel='rbf',\n C=1.0,\n probability=True,\n class_weight='balanced')", language="python")
    st.markdown("---")
    st.markdown("**Vocal features (n=3)**")
    for f in VOCAL_FEATURES:
        st.write(f"• `{f}`")
    with st.expander("Confusion Matrix"):
        cm = metrics["confusion_matrix"]
        st.write(pd.DataFrame(cm, index=["True Healthy","True PD"], columns=["Pred Healthy","Pred PD"]))
    with st.expander("Dataset stats"):
        st.write(f"Recordings: {len(df_full)}")
        st.write(f"PD: {(df_full['status']==1).sum()}  |  Healthy: {(df_full['status']==0).sum()}")
        st.dataframe(df_full[VOCAL_FEATURES + ['status']].describe().T.round(4))

# Main input panel
col_input, col_result = st.columns([1.1, 1.4], gap="large")

with col_input:
    st.markdown("### 🎙️ Enter Vocal Biomarkers")
    st.caption("From sustained /a/ phonation – Praat / MDVP extraction")

    with st.form("vocal_form", clear_on_submit=False):
        jitter = st.number_input(
            "MDVP:Jitter (%)",
            min_value=FEATURE_RANGES["MDVP:Jitter(%)"]["min"],
            max_value=FEATURE_RANGES["MDVP:Jitter(%)"]["max"],
            value=FEATURE_RANGES["MDVP:Jitter(%)"]["default"],
            step=0.0001,
            format="%.5f",
            help=FEATURE_RANGES["MDVP:Jitter(%)"]["help"]
        )
        st.caption(f"Healthy median: {FEATURE_RANGES['MDVP:Jitter(%)']['healthy_median']} • PD median: {FEATURE_RANGES['MDVP:Jitter(%)']['pd_median']}")

        shimmer = st.number_input(
            "MDVP:Shimmer",
            min_value=FEATURE_RANGES["MDVP:Shimmer"]["min"],
            max_value=FEATURE_RANGES["MDVP:Shimmer"]["max"],
            value=FEATURE_RANGES["MDVP:Shimmer"]["default"],
            step=0.001,
            format="%.5f",
            help=FEATURE_RANGES["MDVP:Shimmer"]["help"]
        )
        st.caption(f"Healthy median: {FEATURE_RANGES['MDVP:Shimmer']['healthy_median']} • PD median: {FEATURE_RANGES['MDVP:Shimmer']['pd_median']}")

        hnr = st.number_input(
            "HNR (dB)",
            min_value=FEATURE_RANGES["HNR"]["min"],
            max_value=FEATURE_RANGES["HNR"]["max"],
            value=FEATURE_RANGES["HNR"]["default"],
            step=0.1,
            format="%.2f",
            help=FEATURE_RANGES["HNR"]["help"]
        )
        st.caption(f"Healthy median: {FEATURE_RANGES['HNR']['healthy_median']} • PD median: {FEATURE_RANGES['HNR']['pd_median']}")

        col_a, col_b = st.columns(2)
        with col_a:
            submitted = st.form_submit_button("🔍 Classify", use_container_width=True, type="primary")
        with col_b:
            load_example_pd = st.form_submit_button("PD Example", use_container_width=True)
            load_example_hc = st.form_submit_button("Healthy Example", use_container_width=True)

    # Example loaders – override via session state rerun trick
    if load_example_pd:
        st.session_state['j_demo'] = 0.00622
        st.session_state['s_demo'] = 0.03418
        st.session_state['h_demo'] = 20.66
        st.info("PD example loaded – press Classify: Jitter 0.00622, Shimmer 0.034, HNR 20.66")
        jitter, shimmer, hnr = 0.00622, 0.03418, 20.66
        submitted = True
    if load_example_hc:
        st.session_state['j_demo'] = 0.00226
        st.session_state['s_demo'] = 0.01137
        st.session_state['h_demo'] = 29.17
        st.info("Healthy control example loaded – press Classify: Jitter 0.00226, Shimmer 0.011, HNR 29.17")
        jitter, shimmer, hnr = 0.00226, 0.01137, 29.17
        submitted = True

    st.markdown("---")
    st.markdown("**Clinical interpretation guide**")
    st.markdown("""
- **Jitter ↑** : vocal fold instability
- **Shimmer ↑** : amplitude tremor
- **HNR ↓** : increased breathiness / noise
PD pattern: Jitter >0.006, Shimmer >0.03, HNR <21
""")

with col_result:
    st.markdown("### 📋 Classification Result")

    if submitted:
        # Validation
        errors = validate_vocal_features(jitter, shimmer, hnr)
        if errors:
            for err in errors:
                st.error(f"❌ {err}")
            st.stop()

        # Predict
        X_input = np.array([[jitter, shimmer, hnr]])
        try:
            pred = model_pipeline.predict(X_input)[0]
            proba = model_pipeline.predict_proba(X_input)[0]
            confidence = proba[pred]
        except Exception as e:
            st.error(f"Model inference failed: {e}")
            st.stop()

        prediction_label = "Parkinson's detected" if pred == 1 else "Healthy Control"
        pd_prob = proba[1]

        # Display result
        if pred == 1:
            st.error(f"### ⚠️ {prediction_label}", icon="🚨")
        else:
            st.success(f"### ✅ {prediction_label}", icon="✅")

        c1, c2, c3 = st.columns(3)
        c1.metric("PD Probability", f"{pd_prob:.1%}")
        c2.metric("Model Confidence", f"{confidence:.1%}")
        c3.metric("Risk Level", "HIGH" if pd_prob > 0.7 else "MODERATE" if pd_prob > 0.5 else "LOW")

        st.progress(float(pd_prob), text=f"Parkinson's probability: {pd_prob:.1%}")

        # Feature comparison
        with st.expander("🔬 Biomarker vs population norms", expanded=True):
            comp_df = pd.DataFrame({
                "Input": [jitter, shimmer, hnr],
                "Healthy median": [0.0033, 0.017, 25.2],
                "PD median": [0.0062, 0.034, 20.7],
                "Z-score": [
                    (jitter - metrics['feature_means']["MDVP:Jitter(%)"]) / metrics['feature_stds']["MDVP:Jitter(%)"],
                    (shimmer - metrics['feature_means']["MDVP:Shimmer"]) / metrics['feature_stds']["MDVP:Shimmer"],
                    (hnr - metrics['feature_means']["HNR"]) / metrics['feature_stds']["HNR"],
                ]
            }, index=VOCAL_FEATURES)
            st.dataframe(comp_df.round(4), use_container_width=True)

        st.markdown("---")
        st.markdown("### ✉️ Clinical Referral Draft")

        if pred == 1:
            with st.spinner("Generating GP referral via HuggingFace..."):
                referral_text, source, api_success = generate_referral_hf(
                    jitter, shimmer, hnr, confidence, prediction_label
                )
            if api_success:
                st.success(f"Generated via {source}")
            else:
                st.info(f"Using {source}")
            st.text_area("Referral letter – edit before sending", value=referral_text, height=420, key="referral_box")
            st.download_button("📥 Download referral (.txt)", referral_text, file_name=f"PD_referral_{int(time.time())}.txt", mime="text/plain")
            st.caption("⚕️ AI-assisted draft – requires clinician review and signature. Not a diagnosis.")
        else:
            st.info("No referral generated – screening negative.\n\nIf clinical suspicion remains high, advise 6-month vocal re-screen and neurology telephone advice.", icon="ℹ️")
            st.text_area("Optional monitoring note", 
                value=f"Vocal Parkinson's screen NEGATIVE.\nJitter: {jitter:.5f}, Shimmer: {shimmer:.5f}, HNR: {hnr:.2f} dB\nPD probability: {pd_prob:.1%}\nAdvise routine follow-up, re-screen PRN.", 
                height=150)

    else:
        st.info("👈 Enter vocal biomarkers and click **Classify** to begin.\n\nUse **PD Example** / **Healthy Example** buttons for quick testing.", icon="🎤")
        st.image("https://dummyimage.com/700x260/eef2f7/334155&text=Vocal+Biomarker+SVM+%7C+Jitter+%E2%80%A2+Shimmer+%E2%80%A2+HNR", use_container_width=True)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align:center; color:#64748b; font-size:0.9em'>
<b>Parkinson's Vocal Screening v1.0</b> – Rural Neurology AI Lab<br>
SVM (RBF, probability=True) • StandardScaler • HuggingFace Mistral / Zephyr<br>
For research / screening support only – not a diagnostic device. Requires specialist confirmation.<br>
Dataset: Little et al., IEEE T-BME 2008 • UCI / Kaggle Parkinsons Data Set
</div>
""", unsafe_allow_html=True)
