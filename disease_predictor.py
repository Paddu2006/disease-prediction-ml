# ============================================
# Disease Prediction using Machine Learning
# Author: Padma Shree
# Phase 2 - Project 5
# Algorithms: Logistic Regression,
#             Random Forest, SVM
# ============================================

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from datetime import datetime
import pickle
import os

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, roc_curve, auc,
                             roc_auc_score)

# ─────────────────────────────────────────────
# STEP 1 — SIMULATE PATIENT DATASET
# ─────────────────────────────────────────────

def simulate_dataset(n_patients=500, random_state=42):
    """
    Simulate a genomic + clinical patient dataset.
    Features represent real clinical and genetic markers.
    """
    np.random.seed(random_state)
    n = n_patients

    # Clinical features
    age           = np.random.normal(55, 15, n).clip(20, 90)
    bmi           = np.random.normal(27, 5, n).clip(15, 50)
    blood_pressure = np.random.normal(120, 20, n).clip(70, 200)
    cholesterol   = np.random.normal(200, 40, n).clip(100, 400)
    glucose       = np.random.normal(100, 25, n).clip(60, 300)

    # Genetic markers (0=no variant, 1=has variant)
    brca1_variant = np.random.binomial(1, 0.05, n)
    tp53_variant  = np.random.binomial(1, 0.08, n)
    kras_variant  = np.random.binomial(1, 0.10, n)
    egfr_variant  = np.random.binomial(1, 0.06, n)
    mthfr_variant = np.random.binomial(1, 0.35, n)

    # Family history (0=no, 1=yes)
    family_history = np.random.binomial(1, 0.30, n)

    # Lifestyle
    smoking  = np.random.binomial(1, 0.25, n)
    exercise = np.random.normal(3, 2, n).clip(0, 7)

    # Disease probability based on risk factors
    risk_score = (
        0.02 * age +
        0.05 * bmi +
        0.01 * blood_pressure +
        0.005 * cholesterol +
        0.008 * glucose +
        2.0  * brca1_variant +
        1.5  * tp53_variant +
        1.2  * kras_variant +
        1.0  * egfr_variant +
        0.5  * mthfr_variant +
        1.5  * family_history +
        1.0  * smoking +
        -0.3 * exercise +
        np.random.normal(0, 1, n)
    )

    # Convert to binary outcome
    threshold = np.percentile(risk_score, 65)
    disease   = (risk_score > threshold).astype(int)

    # Create dataframe
    df = pd.DataFrame({
        "age"            : age.round(1),
        "bmi"            : bmi.round(1),
        "blood_pressure" : blood_pressure.round(1),
        "cholesterol"    : cholesterol.round(1),
        "glucose"        : glucose.round(1),
        "brca1_variant"  : brca1_variant,
        "tp53_variant"   : tp53_variant,
        "kras_variant"   : kras_variant,
        "egfr_variant"   : egfr_variant,
        "mthfr_variant"  : mthfr_variant,
        "family_history" : family_history,
        "smoking"        : smoking,
        "exercise_days"  : exercise.round(1),
        "disease"        : disease
    })

    return df

# ─────────────────────────────────────────────
# STEP 2 — TRAIN MODELS
# ─────────────────────────────────────────────

def train_models(df):
    """Train and evaluate multiple ML models."""

    # Features and target
    feature_cols = [c for c in df.columns if c != "disease"]
    X = df[feature_cols]
    y = df["disease"]

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Scale features
    scaler  = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    # Define models
    models = {
        "Logistic Regression": LogisticRegression(random_state=42, max_iter=1000),
        "Random Forest"      : RandomForestClassifier(n_estimators=100, random_state=42),
        "Support Vector Machine": SVC(probability=True, random_state=42)
    }

    results = {}
    trained = {}

    print("\n" + "="*60)
    print("  MODEL TRAINING AND EVALUATION")
    print("="*60)

    for name, model in models.items():
        # Train
        model.fit(X_train_scaled, y_train)

        # Predict
        y_pred      = model.predict(X_test_scaled)
        y_prob      = model.predict_proba(X_test_scaled)[:, 1]

        # Metrics
        accuracy    = accuracy_score(y_test, y_pred)
        auc_score   = roc_auc_score(y_test, y_prob)
        cv_scores   = cross_val_score(model, X_train_scaled, y_train, cv=5)
        cm          = confusion_matrix(y_test, y_pred)
        report      = classification_report(y_test, y_pred, output_dict=True)

        results[name] = {
            "accuracy"  : round(accuracy * 100, 2),
            "auc"       : round(auc_score, 4),
            "cv_mean"   : round(cv_scores.mean() * 100, 2),
            "cv_std"    : round(cv_scores.std() * 100, 2),
            "cm"        : cm,
            "report"    : report,
            "y_test"    : y_test,
            "y_prob"    : y_prob,
            "y_pred"    : y_pred
        }

        trained[name] = model

        print(f"\n  {name}:")
        print(f"    Accuracy         : {accuracy*100:.2f}%")
        print(f"    AUC Score        : {auc_score:.4f}")
        print(f"    CV Score (5-fold): {cv_scores.mean()*100:.2f}% ± {cv_scores.std()*100:.2f}%")
        print(f"    Confusion Matrix :")
        print(f"      TN={cm[0,0]}  FP={cm[0,1]}")
        print(f"      FN={cm[1,0]}  TP={cm[1,1]}")

    print("\n" + "="*60)

    # Best model
    best_name = max(results, key=lambda x: results[x]["auc"])
    print(f"\n  Best model: {best_name}")
    print(f"  AUC Score : {results[best_name]['auc']}")
    print("="*60)

    return results, trained, scaler, X_train, X_test, y_train, y_test, feature_cols

# ─────────────────────────────────────────────
# STEP 3 — VISUALIZE
# ─────────────────────────────────────────────

def visualize_results(results, trained, df, feature_cols):
    """Generate comprehensive ML visualization dashboard."""

    fig = plt.figure(figsize=(18, 14))
    fig.suptitle("Disease Prediction ML — Analysis Dashboard",
                fontsize=14, fontweight="bold")
    gs  = gridspec.GridSpec(2, 3, figure=fig)

    colors = ["#2196F3", "#E91E63", "#4CAF50"]
    names  = list(results.keys())

    # Chart 1 — Model accuracy comparison
    ax1 = fig.add_subplot(gs[0, 0])
    accs = [results[n]["accuracy"] for n in names]
    bars = ax1.bar(["LR", "RF", "SVM"], accs,
                  color=colors, edgecolor="black")
    for bar, val in zip(bars, accs):
        ax1.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.3, f"{val}%",
                ha="center", fontweight="bold")
    ax1.set_title("Model Accuracy Comparison", fontweight="bold")
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_ylim(0, 110)

    # Chart 2 — ROC curves
    ax2 = fig.add_subplot(gs[0, 1])
    for i, name in enumerate(names):
        fpr, tpr, _ = roc_curve(results[name]["y_test"],
                                results[name]["y_prob"])
        ax2.plot(fpr, tpr, color=colors[i], lw=2,
                label=f"{name[:2]} (AUC={results[name]['auc']:.3f})")
    ax2.plot([0,1], [0,1], "k--", lw=1)
    ax2.set_title("ROC Curves", fontweight="bold")
    ax2.set_xlabel("False Positive Rate")
    ax2.set_ylabel("True Positive Rate")
    ax2.legend(fontsize=8)

    # Chart 3 — Confusion matrix (best model)
    ax3 = fig.add_subplot(gs[0, 2])
    best = max(results, key=lambda x: results[x]["auc"])
    cm   = results[best]["cm"]
    im   = ax3.imshow(cm, cmap="Blues")
    ax3.set_xticks([0, 1])
    ax3.set_yticks([0, 1])
    ax3.set_xticklabels(["Healthy", "Disease"])
    ax3.set_yticklabels(["Healthy", "Disease"])
    for i in range(2):
        for j in range(2):
            ax3.text(j, i, str(cm[i,j]),
                    ha="center", va="center",
                    fontsize=14, fontweight="bold",
                    color="white" if cm[i,j] > cm.max()/2 else "black")
    ax3.set_title(f"Confusion Matrix — {best[:2]}",
                 fontweight="bold")
    ax3.set_xlabel("Predicted")
    ax3.set_ylabel("Actual")
    plt.colorbar(im, ax=ax3)

    # Chart 4 — Feature importance (Random Forest)
    ax4 = fig.add_subplot(gs[1, 0:2])
    rf   = trained["Random Forest"]
    importance = rf.feature_importances_
    sorted_idx = np.argsort(importance)[::-1]
    top_features = [feature_cols[i] for i in sorted_idx[:10]]
    top_importance = importance[sorted_idx[:10]]
    bars4 = ax4.barh(top_features[::-1], top_importance[::-1],
                    color="#9C27B0", edgecolor="black")
    ax4.set_title("Top 10 Feature Importances (Random Forest)",
                 fontweight="bold")
    ax4.set_xlabel("Importance Score")

    # Chart 5 — CV scores comparison
    ax5 = fig.add_subplot(gs[1, 2])
    cv_means = [results[n]["cv_mean"] for n in names]
    cv_stds  = [results[n]["cv_std"]  for n in names]
    ax5.bar(["LR", "RF", "SVM"], cv_means,
           yerr=cv_stds, color=colors,
           edgecolor="black", capsize=5)
    ax5.set_title("Cross-Validation Scores", fontweight="bold")
    ax5.set_ylabel("CV Accuracy (%)")
    ax5.set_ylim(0, 110)

    plt.tight_layout()
    filename = "ml_dashboard.png"
    plt.savefig(filename, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n   Dashboard saved as: {filename}")

# ─────────────────────────────────────────────
# STEP 4 — PREDICT NEW PATIENT
# ─────────────────────────────────────────────

def predict_patient(trained, scaler, feature_cols):
    """Predict disease risk for a new patient."""
    print("\n" + "="*60)
    print("  NEW PATIENT PREDICTION")
    print("="*60)
    print("  Enter patient details:\n")

    try:
        age    = float(input("  Age (years)           : "))
        bmi    = float(input("  BMI                   : "))
        bp     = float(input("  Blood pressure (mmHg) : "))
        chol   = float(input("  Cholesterol (mg/dL)   : "))
        gluc   = float(input("  Glucose (mg/dL)       : "))
        brca1  = int(input("  BRCA1 variant (0/1)   : "))
        tp53   = int(input("  TP53 variant (0/1)    : "))
        kras   = int(input("  KRAS variant (0/1)    : "))
        egfr   = int(input("  EGFR variant (0/1)    : "))
        mthfr  = int(input("  MTHFR variant (0/1)   : "))
        fam    = int(input("  Family history (0/1)  : "))
        smoke  = int(input("  Smoking (0/1)         : "))
        exer   = float(input("  Exercise days/week    : "))
    except ValueError:
        print("  Invalid input!")
        return

    patient = np.array([[age, bmi, bp, chol, gluc,
                         brca1, tp53, kras, egfr, mthfr,
                         fam, smoke, exer]])
    patient_scaled = scaler.transform(patient)

    print("\n" + "="*60)
    print("  PREDICTION RESULTS")
    print("="*60)

    predictions = {}
    for name, model in trained.items():
        prob     = model.predict_proba(patient_scaled)[0][1]
        pred     = model.predict(patient_scaled)[0]
        predictions[name] = (pred, prob)
        status   = "DISEASE RISK" if pred == 1 else "LOW RISK"
        print(f"\n  {name}:")
        print(f"    Prediction    : {status}")
        print(f"    Probability   : {prob*100:.1f}%")

    # Ensemble prediction
    avg_prob = np.mean([p for _, p in predictions.values()])
    ensemble = "DISEASE RISK" if avg_prob > 0.5 else "LOW RISK"
    print(f"\n  {'='*40}")
    print(f"  Ensemble Prediction : {ensemble}")
    print(f"  Average Probability : {avg_prob*100:.1f}%")

    if avg_prob > 0.7:
        print("  Risk Level          : HIGH - Immediate consultation recommended")
    elif avg_prob > 0.5:
        print("  Risk Level          : MODERATE - Regular monitoring advised")
    else:
        print("  Risk Level          : LOW - Continue healthy lifestyle")
    print("="*60)

# ─────────────────────────────────────────────
# STEP 5 — SAVE MODEL
# ─────────────────────────────────────────────

def save_model(trained, scaler, feature_cols):
    """Save trained models to disk."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_data = {
        "models"      : trained,
        "scaler"      : scaler,
        "feature_cols": feature_cols,
        "timestamp"   : timestamp
    }
    filename = f"disease_model_{timestamp}.pkl"
    with open(filename, "wb") as f:
        pickle.dump(model_data, f)
    print(f"\n   Model saved as: {filename}")
    return filename

# ─────────────────────────────────────────────
# STEP 6 — EXPORT RESULTS
# ─────────────────────────────────────────────

def export_results(results, df):
    """Export model results and dataset to CSV."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Export dataset
    df.to_csv(f"patient_dataset_{timestamp}.csv", index=False)
    print(f"   Dataset exported: patient_dataset_{timestamp}.csv")

    # Export model comparison
    comparison = pd.DataFrame({
        "Model"   : list(results.keys()),
        "Accuracy": [results[n]["accuracy"] for n in results],
        "AUC"     : [results[n]["auc"] for n in results],
        "CV_Mean" : [results[n]["cv_mean"] for n in results],
        "CV_Std"  : [results[n]["cv_std"] for n in results]
    })
    comparison.to_csv(f"model_comparison_{timestamp}.csv", index=False)
    print(f"   Comparison exported: model_comparison_{timestamp}.csv")

# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("\n" + "="*60)
    print("    Disease Prediction using Machine Learning")
    print("    Author: Padma Shree | Phase 2 - Project 5")
    print("="*60)

    # Step 1 — Simulate dataset
    print("\nStep 1: Simulating patient dataset...")
    df = simulate_dataset(n_patients=500)
    print(f"   Generated {len(df)} patient records")
    print(f"   Features: {len(df.columns)-1}")
    print(f"   Disease cases: {df['disease'].sum()} ({df['disease'].mean()*100:.1f}%)")
    print(f"   Healthy cases: {(1-df['disease']).sum()} ({(1-df['disease'].mean())*100:.1f}%)")

    # Step 2 — Train models
    print("\nStep 2: Training ML models...")
    results, trained, scaler, X_train, X_test, y_train, y_test, feature_cols = train_models(df)

    # Step 3 — Visualize
    print("\nStep 3: Generating visualizations...")
    visualize_results(results, trained, df, feature_cols)

    # Step 4 — Save model
    print("\nStep 4: Saving trained models...")
    save_model(trained, scaler, feature_cols)

    # Step 5 — Export results
    print("\nStep 5: Exporting results...")
    export_results(results, df)

    # Step 6 — Predict new patient
    print("\nStep 6: New patient prediction")
    print("  Would you like to predict for a new patient? (yes/no)")
    ans = input("  >>> ").strip().lower()
    if ans == "yes":
        predict_patient(trained, scaler, feature_cols)

    print("\n" + "="*60)
    print("  PIPELINE COMPLETE!")
    print("="*60)
    print("  Files saved:")
    print("  - ml_dashboard.png")
    print("  - disease_model_*.pkl")
    print("  - patient_dataset_*.csv")
    print("  - model_comparison_*.csv")
    print("\n  Great work, Paddu! 🧬🤖")
    print("="*60)