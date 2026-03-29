# Disease Prediction using Machine Learning

A Python ML project that predicts disease risk using patient
genomic and clinical data with 3 algorithms.
Built as Phase 2 - Project 5 of my bioinformatics-to-tech portfolio.

## What is this project?
Machine learning models trained on patient genomic and clinical
data to predict disease risk — the same concept used in
precision medicine and clinical decision support systems.

## ML Models Used
- Logistic Regression  — Accuracy: 87.00% | AUC: 0.9354
- Random Forest        — Accuracy: 80.00% | AUC: 0.9391 (Best AUC)
- Support Vector Machine — Accuracy: 87.00% | AUC: 0.9292

## Features Used
Clinical: Age, BMI, Blood Pressure, Cholesterol, Glucose
Genetic : BRCA1, TP53, KRAS, EGFR, MTHFR variants
Lifestyle: Family history, Smoking, Exercise

## Sample Prediction
Patient: Age 55, BMI 30, BRCA1+, KRAS+, Smoker, Family history
Result : DISEASE RISK — 89.9% probability
Risk   : HIGH — Immediate consultation recommended

## Features
- Simulates 500 patient genomic and clinical records
- Trains 3 ML models simultaneously
- ROC curves and confusion matrix visualization
- Feature importance analysis
- Cross-validation scoring
- New patient prediction with ensemble voting
- Saves trained model as pickle file
- Exports dataset and results to CSV

## Tech Stack
- Python 3.13
- Scikit-learn
- Pandas
- NumPy
- Matplotlib
- Git + GitHub

## Usage
python disease_predictor.py

## Project Roadmap
- Phase 2 Project 1 - Sequence Alignment Tool - Done
- Phase 2 Project 2 - Gene Expression Analysis - Done
- Phase 2 Project 3 - Protein Structure Analyzer - Done
- Phase 2 Project 4 - Genomic Variant Database - Done
- Phase 2 Project 5 - Disease Prediction ML - Done
- Phase 3 - Advanced Projects - Coming soon

## Author
Padma Shree Jena
Bioinformatics + Tech Enthusiast | Python | R | Bash
GitHub: https://github.com/Paddu2006

## License
MIT License
