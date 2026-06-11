import streamlit as st
import joblib
import numpy as np

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Churn Predictor",
    page_icon="📡",
    layout="wide",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:wght@300;400;500&display=swap');

/* ── Base ── */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #0a0d14;
    color: #e8eaf0;
}

/* ── Hide default header/footer ── */
#MainMenu, footer, header { visibility: hidden; }

/* ── Hero banner ── */
.hero {
    background: linear-gradient(135deg, #0f1623 0%, #111827 50%, #0d1520 100%);
    border: 1px solid #1e2d45;
    border-radius: 20px;
    padding: 3rem 3.5rem 2.5rem;
    margin-bottom: 2.5rem;
    position: relative;
    overflow: hidden;
}
.hero::before {
    content: "";
    position: absolute;
    top: -60px; right: -60px;
    width: 280px; height: 280px;
    background: radial-gradient(circle, rgba(56,189,248,0.12) 0%, transparent 70%);
    pointer-events: none;
}
.hero::after {
    content: "";
    position: absolute;
    bottom: -80px; left: 20%;
    width: 360px; height: 200px;
    background: radial-gradient(ellipse, rgba(139,92,246,0.08) 0%, transparent 70%);
    pointer-events: none;
}
.hero-tag {
    display: inline-block;
    background: rgba(56,189,248,0.12);
    border: 1px solid rgba(56,189,248,0.3);
    color: #38bdf8;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    padding: 0.3rem 0.85rem;
    border-radius: 100px;
    margin-bottom: 1rem;
}
.hero h1 {
    font-family: 'Syne', sans-serif;
    font-size: 2.6rem;
    font-weight: 800;
    line-height: 1.1;
    color: #f0f4ff;
    margin: 0 0 0.7rem;
}
.hero h1 span { color: #38bdf8; }
.hero p {
    color: #7a8499;
    font-size: 1rem;
    font-weight: 300;
    max-width: 520px;
    line-height: 1.6;
    margin: 0;
}

/* ── Section cards ── */
.section-card {
    background: #111827;
    border: 1px solid #1e2d45;
    border-radius: 16px;
    padding: 1.6rem 1.8rem 1.4rem;
    margin-bottom: 1.2rem;
}
.section-title {
    font-family: 'Syne', sans-serif;
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: #38bdf8;
    margin-bottom: 1.2rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}
.section-title::after {
    content: "";
    flex: 1;
    height: 1px;
    background: linear-gradient(to right, #1e2d45, transparent);
}

/* ── Streamlit widget overrides ── */
div[data-testid="stSelectbox"] > label,
div[data-testid="stNumberInput"] > label {
    color: #9aa3b5 !important;
    font-size: 0.82rem !important;
    font-weight: 500 !important;
    letter-spacing: 0.03em;
    margin-bottom: 0.3rem !important;
}

div[data-testid="stSelectbox"] > div > div,
div[data-testid="stNumberInput"] > div > div > input {
    background: #0d1520 !important;
    border: 1px solid #1e2d45 !important;
    border-radius: 10px !important;
    color: #e8eaf0 !important;
    font-size: 0.9rem !important;
}

div[data-testid="stSelectbox"] > div > div:hover,
div[data-testid="stNumberInput"] > div > div > input:focus {
    border-color: #38bdf8 !important;
    box-shadow: 0 0 0 2px rgba(56,189,248,0.15) !important;
}

/* ── Predict button ── */
div[data-testid="stButton"] > button {
    width: 100%;
    background: linear-gradient(135deg, #0ea5e9 0%, #6366f1 100%);
    color: white;
    font-family: 'Syne', sans-serif;
    font-weight: 700;
    font-size: 1rem;
    letter-spacing: 0.06em;
    border: none;
    border-radius: 12px;
    padding: 0.85rem 2rem;
    cursor: pointer;
    transition: opacity 0.2s, transform 0.15s;
    margin-top: 0.5rem;
}
div[data-testid="stButton"] > button:hover {
    opacity: 0.88;
    transform: translateY(-1px);
}

/* ── Result boxes ── */
div[data-testid="stAlert"] {
    border-radius: 14px !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 600 !important;
    font-size: 1.05rem !important;
    border-left-width: 4px !important;
}

/* ── Stat pills ── */
.stat-row {
    display: flex;
    gap: 1rem;
    margin-top: 1rem;
}
.stat-pill {
    flex: 1;
    background: #0d1520;
    border: 1px solid #1e2d45;
    border-radius: 12px;
    padding: 0.9rem 1rem;
    text-align: center;
}
.stat-pill .val {
    font-family: 'Syne', sans-serif;
    font-size: 1.4rem;
    font-weight: 800;
    color: #38bdf8;
}
.stat-pill .lbl {
    font-size: 0.7rem;
    color: #5a6478;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-top: 0.2rem;
}

div[data-testid="column"] { gap: 0 !important; }
</style>
""", unsafe_allow_html=True)

# ── Load model ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    return joblib.load("customer_churn_model.pkl")

model = load_model()

# ── Hero ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <div class="hero-tag">📡 ML-Powered Analytics</div>
  <h1>Customer Churn<br><span>Prediction</span></h1>
  <p>Enter customer details below to predict the likelihood of churn using a trained Random Forest model.</p>
  <div class="stat-row">
    <div class="stat-pill"><div class="val">RF</div><div class="lbl">Model</div></div>
    <div class="stat-pill"><div class="val">19</div><div class="lbl">Features</div></div>
    <div class="stat-pill"><div class="val">~80%</div><div class="lbl">Accuracy</div></div>
  </div>
</div>
""", unsafe_allow_html=True)

# ── Layout: 3 columns ─────────────────────────────────────────────────────────
col1, col2, col3 = st.columns([1, 1, 1], gap="medium")

# ── Column 1: Demographics & Account ─────────────────────────────────────────
with col1:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">👤 Demographics</div>', unsafe_allow_html=True)

    gender = st.selectbox("Gender", ["Female", "Male"])
    gender = 1 if gender == "Male" else 0

    senior = st.selectbox("Senior Citizen", ["No", "Yes"])
    SeniorCitizen = 1 if senior == "Yes" else 0

    partner = st.selectbox("Partner", ["No", "Yes"])
    Partner = 1 if partner == "Yes" else 0

    dep = st.selectbox("Dependents", ["No", "Yes"])
    Dependents = 1 if dep == "Yes" else 0

    tenure = st.number_input("Tenure (months)", min_value=0, max_value=72, step=1, value=12)

    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">💳 Billing</div>', unsafe_allow_html=True)

    Contract = st.selectbox("Contract Type", {0: "Month-to-Month", 1: "One Year", 2: "Two Year"}.keys(),
                             format_func=lambda x: {0: "Month-to-Month", 1: "One Year", 2: "Two Year"}[x])

    paperless = st.selectbox("Paperless Billing", ["No", "Yes"])
    PaperlessBilling = 1 if paperless == "Yes" else 0

    PaymentMethod = st.selectbox("Payment Method",
                                  [0, 1, 2, 3],
                                  format_func=lambda x: {
                                      0: "Electronic Check",
                                      1: "Mailed Check",
                                      2: "Bank Transfer",
                                      3: "Credit Card"
                                  }[x])

    MonthlyCharges = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=200.0, step=0.01, value=65.0)
    TotalCharges = st.number_input("Total Charges ($)", min_value=0.0, max_value=10000.0, step=0.01, value=1200.0)

    st.markdown('</div>', unsafe_allow_html=True)

# ── Column 2: Phone & Internet Services ──────────────────────────────────────
with col2:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">📞 Phone Services</div>', unsafe_allow_html=True)

    phone = st.selectbox("Phone Service", ["No", "Yes"])
    PhoneService = 1 if phone == "Yes" else 0

    MultipleLines = st.selectbox("Multiple Lines",
                                  [0, 1],
                                  format_func=lambda x: {0: "No", 1: "Yes"}[x])

    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">🌐 Internet Services</div>', unsafe_allow_html=True)

    InternetService = st.selectbox("Internet Service",
                                    [0, 1, 2],
                                    format_func=lambda x: {0: "No", 1: "DSL", 2: "Fiber Optic"}[x])

    OnlineSecurity = st.selectbox("Online Security",
                                   [0, 1],
                                   format_func=lambda x: {0: "No", 1: "Yes"}[x])

    OnlineBackup = st.selectbox("Online Backup",
                                 [0, 1],
                                 format_func=lambda x: {0: "No", 1: "Yes"}[x])

    DeviceProtection = st.selectbox("Device Protection",
                                     [0, 1],
                                     format_func=lambda x: {0: "No", 1: "Yes"}[x])

    TechSupport = st.selectbox("Tech Support",
                                [0, 1],
                                format_func=lambda x: {0: "No", 1: "Yes"}[x])

    StreamingTV = st.selectbox("Streaming TV",
                                [0, 1],
                                format_func=lambda x: {0: "No", 1: "Yes"}[x])

    StreamingMovies = st.selectbox("Streaming Movies",
                                    [0, 1],
                                    format_func=lambda x: {0: "No", 1: "Yes"}[x])

    st.markdown('</div>', unsafe_allow_html=True)

# ── Column 3: Summary + Predict ───────────────────────────────────────────────
with col3:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">📋 Input Summary</div>', unsafe_allow_html=True)

    summary_data = {
        "Gender": "Male" if gender == 1 else "Female",
        "Senior Citizen": "Yes" if SeniorCitizen else "No",
        "Partner": "Yes" if Partner else "No",
        "Dependents": "Yes" if Dependents else "No",
        "Tenure": f"{int(tenure)} mo",
        "Phone Service": "Yes" if PhoneService else "No",
        "Internet": {0: "None", 1: "DSL", 2: "Fiber"}[InternetService],
        "Contract": {0: "Monthly", 1: "1-Year", 2: "2-Year"}[Contract],
        "Monthly $": f"${MonthlyCharges:.2f}",
        "Total $": f"${TotalCharges:.2f}",
    }

    for k, v in summary_data.items():
        st.markdown(
            f'<div style="display:flex;justify-content:space-between;padding:0.35rem 0;'
            f'border-bottom:1px solid #1a2235;font-size:0.83rem;">'
            f'<span style="color:#5a6478">{k}</span>'
            f'<span style="color:#e8eaf0;font-weight:500">{v}</span></div>',
            unsafe_allow_html=True
        )

    st.markdown('</div>', unsafe_allow_html=True)

    # ── Predict button ──
    st.markdown("<br>", unsafe_allow_html=True)
    predict_clicked = st.button("⚡ Run Prediction", use_container_width=True)

    if predict_clicked:
        data = np.array([[gender, SeniorCitizen, Partner,
                          Dependents, tenure, PhoneService,
                          MultipleLines, InternetService,
                          OnlineSecurity, OnlineBackup,
                          DeviceProtection, TechSupport,
                          StreamingTV, StreamingMovies,
                          Contract, PaperlessBilling,
                          PaymentMethod, MonthlyCharges,
                          TotalCharges]])

        prediction = model.predict(data)
        proba = model.predict_proba(data)[0]

        churn_prob = proba[1] * 100
        stay_prob  = proba[0] * 100

        st.markdown("<br>", unsafe_allow_html=True)

        if prediction[0] == 1:
            st.error(f"⚠️ High Churn Risk — {churn_prob:.1f}% probability")
            st.markdown(
                f'<div style="background:#1a0e0e;border:1px solid #7f1d1d;border-radius:12px;'
                f'padding:1rem 1.2rem;margin-top:0.8rem;">'
                f'<div style="font-size:0.8rem;color:#f87171;font-weight:600;margin-bottom:0.5rem">RISK BREAKDOWN</div>'
                f'<div style="display:flex;justify-content:space-between;font-size:0.85rem;">'
                f'<span style="color:#9aa3b5">Churn Probability</span>'
                f'<span style="color:#f87171;font-weight:700">{churn_prob:.1f}%</span></div>'
                f'<div style="background:#2d1212;border-radius:6px;height:8px;margin-top:0.5rem;">'
                f'<div style="background:#ef4444;width:{churn_prob:.1f}%;height:100%;border-radius:6px;"></div></div>'
                f'</div>',
                unsafe_allow_html=True
            )
        else:
            st.success(f"✅ Low Churn Risk — {stay_prob:.1f}% retention probability")
            st.markdown(
                f'<div style="background:#071a12;border:1px solid #14532d;border-radius:12px;'
                f'padding:1rem 1.2rem;margin-top:0.8rem;">'
                f'<div style="font-size:0.8rem;color:#4ade80;font-weight:600;margin-bottom:0.5rem">RETENTION SCORE</div>'
                f'<div style="display:flex;justify-content:space-between;font-size:0.85rem;">'
                f'<span style="color:#9aa3b5">Stay Probability</span>'
                f'<span style="color:#4ade80;font-weight:700">{stay_prob:.1f}%</span></div>'
                f'<div style="background:#0d2a1a;border-radius:6px;height:8px;margin-top:0.5rem;">'
                f'<div style="background:#22c55e;width:{stay_prob:.1f}%;height:100%;border-radius:6px;"></div></div>'
                f'</div>',
                unsafe_allow_html=True
            )
