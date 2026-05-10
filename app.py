"""
Customer Churn Prediction — Hugging Face Space
Gradio front-end for the trained TensorFlow/Keras model.
"""

import pickle
import numpy as np
import gradio as gr
import tensorflow as tf

# ── Load artifacts ────────────────────────────────────────────────────────────
model = tf.keras.models.load_model("churn_model.keras")

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

with open("feature_columns.pkl", "rb") as f:
    feature_columns = pickle.load(f)

print(f"Model loaded  |  {len(feature_columns)} features expected")

# ── Preprocessing helper (mirrors the notebook exactly) ──────────────────────
BINARY_MAP   = {"Yes": 1, "No": 0}
GENDER_MAP   = {"Male": 1, "Female": 0}

def build_feature_vector(
    gender, senior_citizen, partner, dependents,
    tenure, phone_service, multiple_lines,
    online_security, online_backup, device_protection,
    tech_support, streaming_tv, streaming_movies,
    paperless_billing, monthly_charges, total_charges,
    internet_service, contract, payment_method
):
    """
    Replicates the notebook's LabelEncoder + get_dummies + feature-engineering
    pipeline and returns a (1, n_features) numpy array ready for the scaler.
    """
    raw = {
        "gender":             GENDER_MAP[gender],
        "SeniorCitizen":      int(senior_citizen),
        "Partner":            BINARY_MAP[partner],
        "Dependents":         BINARY_MAP[dependents],
        "tenure":             float(tenure),
        "PhoneService":       BINARY_MAP[phone_service],
        "MultipleLines":      1 if multiple_lines == "Yes" else 0,
        "OnlineSecurity":     1 if online_security  == "Yes" else 0,
        "OnlineBackup":       1 if online_backup    == "Yes" else 0,
        "DeviceProtection":   1 if device_protection== "Yes" else 0,
        "TechSupport":        1 if tech_support     == "Yes" else 0,
        "StreamingTV":        1 if streaming_tv     == "Yes" else 0,
        "StreamingMovies":    1 if streaming_movies == "Yes" else 0,
        "PaperlessBilling":   BINARY_MAP[paperless_billing],
        "MonthlyCharges":     float(monthly_charges),
        "TotalCharges":       float(total_charges),
        # One-hot: InternetService (DSL = reference / dropped)
        "InternetService_Fiber optic": 1 if internet_service == "Fiber optic" else 0,
        "InternetService_No":          1 if internet_service == "No" else 0,
        # One-hot: Contract (Month-to-month = reference / dropped)
        "Contract_One year":  1 if contract == "One year"  else 0,
        "Contract_Two year":  1 if contract == "Two year"  else 0,
        # One-hot: PaymentMethod (Bank transfer automatic = reference / dropped)
        "PaymentMethod_Credit card (automatic)": 1 if payment_method == "Credit card (automatic)" else 0,
        "PaymentMethod_Electronic check":        1 if payment_method == "Electronic check"        else 0,
        "PaymentMethod_Mailed check":            1 if payment_method == "Mailed check"            else 0,
        # Engineered feature
        "ChargesPerTenure": float(monthly_charges) / (float(tenure) + 1),
    }

    # Align with the exact column order the model was trained on
    vec = np.array([[raw[col] for col in feature_columns]], dtype=np.float32)
    vec = scaler.transform(vec)
    return vec


# ── Prediction function called by Gradio ─────────────────────────────────────
def predict_churn(
    gender, senior_citizen, partner, dependents,
    tenure, phone_service, multiple_lines,
    online_security, online_backup, device_protection,
    tech_support, streaming_tv, streaming_movies,
    paperless_billing, monthly_charges, total_charges,
    internet_service, contract, payment_method
):
    vec  = build_feature_vector(
        gender, senior_citizen, partner, dependents,
        tenure, phone_service, multiple_lines,
        online_security, online_backup, device_protection,
        tech_support, streaming_tv, streaming_movies,
        paperless_billing, monthly_charges, total_charges,
        internet_service, contract, payment_method
    )
    prob = float(model.predict(vec, verbose=0)[0][0])

    # Risk tier
    if prob < 0.30:
        tier  = "🟢 Low Risk"
        color = "#2ecc71"
        advice = "This customer is likely to stay. Focus on maintaining satisfaction."
    elif prob < 0.55:
        tier  = "🟡 Medium Risk"
        color = "#f39c12"
        advice = "Monitor this customer and consider a proactive retention offer."
    else:
        tier  = "🔴 High Risk"
        color = "#e74c3c"
        advice = "Immediate retention action recommended — discount, upgrade, or personal outreach."

    label = f"Churn probability: **{prob:.1%}**"

    return (
        gr.update(value=label),
        gr.update(value=tier),
        gr.update(value=advice),
        {
            "Will NOT Churn": round(1 - prob, 4),
            "Will Churn":     round(prob, 4),
        },
    )


# ── Gradio UI ─────────────────────────────────────────────────────────────────
with gr.Blocks(
    title="Customer Churn Predictor",
    theme=gr.themes.Soft(primary_hue="emerald"),
    css="""
        .header { text-align: center; padding: 12px 0 4px; }
        .result-box { border-radius: 12px; padding: 16px; margin-top: 8px; }
        footer { display: none !important; }
    """,
) as demo:

    # ── Header ───────────────────────────────────────────────────────────────
    gr.HTML("""
        <div class="header">
            <h1>📡 Customer Churn Predictor</h1>
            <p style="color:#6b7280">
                Deep-learning model trained on the IBM Telco dataset &nbsp;|&nbsp;
                Architecture: Dense 256 → 128 → 64 → 32 → Sigmoid
            </p>
        </div>
    """)

    # ── Input form ────────────────────────────────────────────────────────────
    with gr.Row():
        # Left column — demographics & account
        with gr.Column():
            gr.Markdown("### 👤 Customer Demographics")
            gender          = gr.Radio(["Male", "Female"], label="Gender", value="Male")
            senior_citizen  = gr.Checkbox(label="Senior Citizen (65+)")
            partner         = gr.Radio(["Yes", "No"], label="Has Partner", value="No")
            dependents      = gr.Radio(["Yes", "No"], label="Has Dependents", value="No")

            gr.Markdown("### 📅 Account Info")
            tenure          = gr.Slider(0, 72, value=12, step=1, label="Tenure (months)")
            monthly_charges = gr.Slider(18.0, 120.0, value=65.0, step=0.5, label="Monthly Charges ($)")
            total_charges   = gr.Slider(0.0, 9000.0, value=780.0, step=10.0, label="Total Charges ($)")
            paperless_billing = gr.Radio(["Yes", "No"], label="Paperless Billing", value="Yes")

        # Middle column — services
        with gr.Column():
            gr.Markdown("### 📞 Phone Services")
            phone_service   = gr.Radio(["Yes", "No"], label="Phone Service", value="Yes")
            multiple_lines  = gr.Radio(["Yes", "No", "No phone service"],
                                       label="Multiple Lines", value="No")

            gr.Markdown("### 🌐 Internet Services")
            internet_service= gr.Radio(["DSL", "Fiber optic", "No"],
                                       label="Internet Service", value="DSL")
            online_security = gr.Radio(["Yes", "No", "No internet service"],
                                       label="Online Security", value="No")
            online_backup   = gr.Radio(["Yes", "No", "No internet service"],
                                       label="Online Backup", value="No")
            device_protection=gr.Radio(["Yes", "No", "No internet service"],
                                       label="Device Protection", value="No")
            tech_support    = gr.Radio(["Yes", "No", "No internet service"],
                                       label="Tech Support", value="No")
            streaming_tv    = gr.Radio(["Yes", "No", "No internet service"],
                                       label="Streaming TV", value="No")
            streaming_movies= gr.Radio(["Yes", "No", "No internet service"],
                                       label="Streaming Movies", value="No")

        # Right column — contract & results
        with gr.Column():
            gr.Markdown("### 📄 Contract & Payment")
            contract        = gr.Radio(["Month-to-month", "One year", "Two year"],
                                       label="Contract Type", value="Month-to-month")
            payment_method  = gr.Dropdown(
                ["Electronic check", "Mailed check",
                 "Bank transfer (automatic)", "Credit card (automatic)"],
                label="Payment Method", value="Electronic check"
            )

            gr.Markdown("### 🔮 Prediction")
            predict_btn     = gr.Button("Predict Churn", variant="primary", size="lg")

            prob_label  = gr.Markdown("*Fill in the form and click Predict*")
            risk_label  = gr.Markdown("")
            advice_text = gr.Markdown("")
            bar_chart   = gr.BarPlot(
                x="Category", y="Probability",
                title="Churn Probability Breakdown",
                color="Category",
                color_map={"Will NOT Churn": "#2ecc71", "Will Churn": "#e74c3c"},
                visible=False,          # shown after first prediction
            )

    # ── Wire up button ────────────────────────────────────────────────────────
    all_inputs = [
        gender, senior_citizen, partner, dependents,
        tenure, phone_service, multiple_lines,
        online_security, online_backup, device_protection,
        tech_support, streaming_tv, streaming_movies,
        paperless_billing, monthly_charges, total_charges,
        internet_service, contract, payment_method,
    ]

    def wrapped_predict(*args):
        prob_md, risk_md, advice_md, chart_data = predict_churn(*args)
        import pandas as pd
        df_chart = pd.DataFrame({
            "Category":    list(chart_data.keys()),
            "Probability": list(chart_data.values()),
        })
        return (
            prob_md,
            risk_md,
            advice_md,
            gr.BarPlot(value=df_chart, visible=True,
                       x="Category", y="Probability",
                       color="Category",
                       color_map={"Will NOT Churn": "#2ecc71", "Will Churn": "#e74c3c"},
                       title="Churn Probability Breakdown"),
        )

    predict_btn.click(
        fn=wrapped_predict,
        inputs=all_inputs,
        outputs=[prob_label, risk_label, advice_text, bar_chart],
    )

    # ── Footer ────────────────────────────────────────────────────────────────
    gr.Markdown("""
    ---
    **Model details:** 4-block Dense neural network with BatchNorm + Dropout, trained with SMOTE
    oversampling and early stopping on AUC-ROC. Dataset: [IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn).
    """)

demo.launch()
