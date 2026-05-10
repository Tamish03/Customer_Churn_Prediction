---
title: Customer Churn Predictor
emoji: 📡
colorFrom: green
colorTo: red
sdk: gradio
sdk_version: 4.44.0
app_file: app.py
pinned: false
license: mit
---

# 📡 Customer Churn Predictor

A deep-learning web app that predicts whether a telecom customer will churn,
built as a first end-to-end DL project.

## Model Architecture

```
Input (24 features)
   ↓
Dense(256) → BatchNorm → ReLU → Dropout(0.3)
   ↓
Dense(128) → BatchNorm → ReLU → Dropout(0.3)
   ↓
Dense(64)  → BatchNorm → ReLU → Dropout(0.21)
   ↓
Dense(32)  → ReLU
   ↓
Dense(1)   → Sigmoid → Churn Probability
```

## Training Highlights

| Detail | Value |
|--------|-------|
| Dataset | IBM Telco Customer Churn (Kaggle) |
| Class imbalance fix | SMOTE oversampling |
| Optimizer | Adam (lr=1e-3) |
| Loss | Binary Cross-Entropy |
| Callbacks | EarlyStopping, ReduceLROnPlateau, ModelCheckpoint |
| Monitored metric | val_AUC-ROC |

## Files

| File | Purpose |
|------|---------|
| `app.py` | Gradio UI + inference logic |
| `churn_model.keras` | Trained Keras model |
| `scaler.pkl` | Fitted StandardScaler |
| `feature_columns.pkl` | Exact feature order used during training |
| `requirements.txt` | Python dependencies |
