# 🧠 Parkinson's Vocal Biomarker Screening – Rural Neurology AI

Streamlit clinical decision support tool for early Parkinson's Disease detection in underserved rural clinics using vocal acoustic biomarkers + Generative AI referral drafting.

Built for: **Open-ended AI/ML Lab – Rural Neurological Screening**

---

## 1. Clinical Problem

Rural neurological clinics lack:
- MDS-UPDRS certified raters
- DaTscan / SPECT access
- Movement disorders specialists

Vocal dysphonia is one of the earliest PD signs (85%+ prevalence). Jitter, Shimmer, and HNR can be extracted with a smartphone / Praat in 60 seconds, enabling tele-screening.

## 2. ML Pipeline

**Dataset:** Parkinson's Disease – UCI / Kaggle  
`parkinsons.csv` – 195 recordings, 31 subjects, 23 PD / 8 Healthy  
Source: Little MA et al., IEEE T-BME 2008  
https://www.kaggle.com/datasets/vikasukani/parkinsons-disease-data-set

**Features (vocal biomarkers):**
- `MDVP:Jitter(%)` – cycle-to-cycle F0 variation. PD ↑ (healthy median 0.0033, PD 0.0062)
- `MDVP:Shimmer` – amplitude variation. PD ↑ (healthy 0.017, PD 0.034)
- `HNR` – Harmonics-to-Noise Ratio dB. PD ↓ (healthy 25.2 dB, PD 20.7 dB)

**Model:**
```python
Pipeline([
  ('scaler', StandardScaler()),
  ('svm', SVC(kernel='rbf', C=1.0, gamma='scale',
              probability=True, class_weight='balanced', random_state=42))
])
```
- `@st.cache_resource` – trains once, cached
- Train/test 80/20 stratified
- Accuracy (3-feature RBF): ~62–68% test – appropriate for triage screening, NOT diagnosis
- Outputs `predict_proba` confidence

## 3. Generative AI Referral

If `prediction == 1 (PD)`:
- Calls **HuggingFace Inference API**
- Model cascade: `mistralai/Mistral-7B-Instruct-v0.3` → `zephyr-7b-beta` → `Mistral-7B-Instruct-v0.2`
- Prompt includes: jitter, shimmer, HNR values, SVM confidence, request for GP→Neurologist referral
- Robust handling:
  - `InferenceClient` (huggingface_hub) chat.completions first
  - Legacy `text_generation` fallback
  - Raw REST POST fallback
  - Full clinical template fallback on timeout / 401 / rate-limit
- API key via `python-dotenv`: `HF_API_KEY` in `.env`

Output rendered in `st.text_area` – editable, downloadable .txt

## 4. Streamlit Interface

- **Left input panel:** number_input sliders with clinical reference ranges
  - Jitter: 0.001–0.035 (default 0.006)
  - Shimmer: 0.009–0.120 (default 0.030)
  - HNR: 8–34 dB (default 21.5)
  - Buttons: Classify / PD Example / Healthy Example
- **Right results panel:**
  - Classification: Parkinson's detected / Healthy Control
  - PD probability %, Model confidence %, Risk Level
  - Biomarker vs population norms (Z-score table)
  - Referral draft box (if PD)
- **Sidebar:** model accuracy, confusion matrix, dataset stats

**Error handling:**
- Vocal feature validation: missing / NaN / out-of-range → `st.error`, blocks inference
- HF API failure → `st.warning`, fallback template rendered, app never crashes
- Dataset missing → graceful `st.stop()` with download link

## 5. Quick Start

```bash
git clone <repo>
cd parkinsons-vocal-screen

# 1. dataset
# Download parkinsons.csv from Kaggle and place in project root
# https://www.kaggle.com/datasets/vikasukani/parkinsons-disease-data-set
# or: wget https://archive.ics.uci.edu/ml/machine-learning-databases/parkinsons/parkinsons.data -O parkinsons.csv

# 2. environment
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. API key
cp .env.example .env
# edit .env -> HF_API_KEY=hf_...

# 4. run
streamlit run app.py
```

Open http://localhost:8501

Test values:
- **PD Example:** Jitter 0.00622 / Shimmer 0.03418 / HNR 20.66 → ~72% PD prob
- **Healthy:** Jitter 0.00226 / Shimmer 0.01137 / HNR 29.17 → ~18% PD prob

## 6. File Structure

```
app.py              # Full Streamlit + SVM + HF pipeline, commented
requirements.txt    # streamlit, scikit-learn, pandas, huggingface_hub, python-dotenv, requests
.env.example        # HF_API_KEY template
parkinsons.csv      # UCI Parkinsons dataset (195 rows)
README.md           # this file
```

## 7. Ethical / Clinical Disclaimer

- **Screening support only – NOT a diagnostic device**
- Requires clinician verification, MDS-UPDRS, specialist confirmation
- Designed for rural triage / referral prioritization
- AI referral draft must be reviewed and signed by licensed clinician
- Dataset bias: 23 PD / 8 Healthy, mostly early-stage, English /a/ phonation

Citation:
Little MA, McSharry PE, Hunter EJ, Ramig LO. 
'Suitability of dysphonia measurements for telemonitoring of Parkinson's disease.'
IEEE Trans Biomed Eng. 2008.

---

MIT / Research Use – Rural Neurology AI Lab 2025-2026
