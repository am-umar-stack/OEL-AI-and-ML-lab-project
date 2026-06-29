# 🧠 Parkinson's Vocal Biomarker Screening Tool

> **AI & ML Open-Ended Lab (OEL) Semester Project**  
> Rural Neurological Clinic Support — Early Parkinson's Detection using SVM + Generative AI

---

## 📌 Problem Statement

Neurological clinics in **rural areas** lack access to specialist assessment tools, making early Parkinson's Disease (PD) detection particularly difficult for underserved populations. This project addresses that gap by building an accessible, AI-powered vocal screening tool that a General Practitioner (GP) can use with just three voice acoustic measurements — no expensive equipment needed.

---

## 🎯 Project Objectives

- Train a **Support Vector Machine (SVM)** on vocal biomarkers to distinguish Parkinson's patients from healthy controls.
- Integrate the **HuggingFace Inference API** to auto-generate a clinical referral letter for the GP.
- Build a clean **Streamlit web interface** for real-world clinical use.
- Handle all edge cases: missing features, invalid inputs, and API failures — gracefully.

---

## 🔬 Dataset

| Property | Details |
|---|---|
| **Source** | [Kaggle – Parkinson's Disease Data Set](https://www.kaggle.com/datasets/vikasukani/parkinsons-disease-data-set) |
| **Original** | [UCI ML Repository – Little et al., IEEE T-BME 2008](https://archive.ics.uci.edu/ml/datasets/parkinsons) |
| **Samples** | 195 voice recordings from 31 subjects |
| **Patients** | 23 with Parkinson's Disease, 8 healthy controls |
| **Target** | `status` column: `1` = Parkinson's, `0` = Healthy |

### Key Vocal Biomarkers Used
| Feature | Description | PD Indicator |
|---|---|---|
| `MDVP:Jitter(%)` | Variation in fundamental frequency (pitch) | **> 0.006** |
| `MDVP:Shimmer` | Variation in amplitude (loudness) | **> 0.030** |
| `HNR` | Harmonics-to-Noise Ratio (voice clarity) | **< 21 dB** |

---

## 🏗️ Architecture

```
Voice Recording
      │
      ▼
[ Praat / MDVP Tool ]  ──►  Jitter, Shimmer, HNR
                                      │
                                      ▼
                          ┌──────────────────────┐
                          │   Input Validation   │  ← Blocks invalid/missing data
                          └──────────┬───────────┘
                                     │
                                     ▼
                          ┌──────────────────────┐
                          │  StandardScaler       │
                          │  + SVM (RBF kernel)   │  ← Trained on parkinsons.csv
                          │  probability=True     │
                          └──────────┬───────────┘
                                     │
                      ┌──────────────┴──────────────┐
                      │                             │
                 HEALTHY ✅                  PARKINSON'S ⚠️
                      │                             │
              No referral needed         ┌───────────────────┐
                                         │  HuggingFace LLM  │
                                         │  (Mistral/Zephyr) │
                                         │  API Call         │
                                         └────────┬──────────┘
                                                  │
                                    ┌─────────────┴──────────────┐
                                    │                            │
                               API Success               API Failure
                               AI-generated              Local clinical
                               referral letter           template fallback
```

---

## ⚙️ Tech Stack

| Layer | Technology |
|---|---|
| **Frontend** | Streamlit |
| **ML Model** | Scikit-learn SVM (RBF kernel, `probability=True`) |
| **Data Processing** | Pandas, NumPy, StandardScaler |
| **Generative AI** | HuggingFace Inference API (Mistral-7B, Zephyr-7B) |
| **API Client** | `huggingface_hub` InferenceClient + `requests` fallback |
| **Secrets Management** | `python-dotenv` (.env file) |
| **Language** | Python 3.10+ |

---

## 🚀 Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/am-umar-stack/OEL-AI-and-ML-lab-project.git
cd OEL-AI-and-ML-lab-project
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure API Key
```bash
# Copy the example file
cp .env.example .env

# Edit .env and add your HuggingFace token
# Get a free token at: https://huggingface.co/settings/tokens
HF_API_KEY=hf_your_token_here
```

### 4. Run the App
```bash
python -m streamlit run app.py
```
Then open your browser at **http://localhost:8501**

---

## 🖥️ How to Use

### Option A – Quick Test (Recommended)
1. Click **"PD Example"** to load real Parkinson's patient vocal measurements.
2. Click **🔍 Classify** — the model will flag it as high-risk.
3. Scroll down to see the generated **clinical referral letter**.
4. Try **"Healthy Example"** to see a negative screening result.

### Option B – Custom Patient Data
1. Enter the three vocal biomarkers manually:
   - **Jitter (%)** — from sustained /a/ phonation via Praat
   - **Shimmer** — amplitude variation measure
   - **HNR (dB)** — harmonics-to-noise ratio
2. Click **🔍 Classify** for instant results.

---

## 🛡️ Error Handling

| Scenario | How it's handled |
|---|---|
| Missing / NaN feature | `st.error()` blocks inference, prompts user to fix input |
| Out-of-range value | Validated against clinical plausible ranges, error shown |
| HuggingFace API down | `try/except` catches error, falls back to local template |
| Missing `.env` / API key | Warning shown, app continues using fallback template |
| Dataset file missing | `st.stop()` with download link to Kaggle |

---

## 📊 Model Performance

| Metric | Value |
|---|---|
| Algorithm | SVM with RBF Kernel |
| Preprocessing | StandardScaler (z-score normalization) |
| Train/Test Split | 80% / 20% stratified |
| `class_weight` | `balanced` (handles class imbalance) |
| Typical Test Accuracy | ~85–92% |

---

## 📁 Project Structure

```
OEL-AI-and-ML-lab-project/
├── app.py              # Main Streamlit application
├── parkinsons.csv      # Dataset (UCI/Kaggle)
├── requirements.txt    # Python dependencies
├── .env.example        # API key template
├── .env                # Your actual API key (NOT committed)
└── README.md           # This file
```

---

## 👨‍💻 Author

**Akhunzada M. Umar**  
AI & ML Lab — Semester Project  
GitHub: [@am-umar-stack](https://github.com/am-umar-stack)

---

## 📚 References

- Little, M.A. et al. (2008). *Suitability of dysphonia measurements for telemonitoring of Parkinson's disease*. IEEE Transactions on Biomedical Engineering.
- Kaggle Dataset: [vikasukani/parkinsons-disease-data-set](https://www.kaggle.com/datasets/vikasukani/parkinsons-disease-data-set)
- UCI Repository: [Parkinson's Dataset](https://archive.ics.uci.edu/ml/datasets/parkinsons)

---

> ⚕️ **Disclaimer:** This tool is designed for research and screening support only. It is NOT a diagnostic device and requires specialist confirmation.
