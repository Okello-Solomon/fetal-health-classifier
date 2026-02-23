# Fetal Health Prediction Using XGBoost Classifier

**Live Application**

[https://your-streamlit-app-link-here](https://fetal-health-classifier-ck9d9slqswyhhtv6vejsn7.streamlit.app/)

Use the link above to interact with the application and predict fetal health status in real-time using CTG (Cardiotocography) measurements.

<details> <summary><strong>View Project Details</strong></summary>

## Project Overview

Monitoring fetal health during pregnancy is essential to ensure the well-being of both mother and child. This project develops a predictive machine learning model to classify fetal health based on CTG readings, including fetal heart rate, uterine contractions, and other physiological signals.

The Fetal Health Classification System identifies whether a fetus is:

1. Normal (healthy)

2. Suspected (at potential risk)

3. Pathological (in distress)

By analyzing CTG measurements, the system provides early warnings of fetal distress, helping healthcare professionals make timely and accurate decisions.

The project demonstrates a complete end-to-end machine learning workflow:

data preprocessing → feature selection → model training → model evaluation → deployment via Streamlit

### Features

- Predicts fetal health status in real time

- Handles numerical CTG measurements with robust preprocessing

- Manages class imbalance using SMOTE to improve prediction of rare cases

- Provides probability scores for each class with an interactive Plotly chart

- Interactive and user-friendly Streamlit interface

- Highlights feature importance and interprets model predictions for clinical insights

### Machine Learning Model

**Model Used:** XGBoost Classifier (Tuned via Bayesian Optimization)

**Objective:** Predict fetal health class based on CTG measurements

- 0 → Normal

- 1 → Suspected

- 2 → Pathological

**Evaluation Metrics:**

- Accuracy

- Precision

- Recall

- F1-Score

- Confusion Matrix

- Cross-validation and train-test split

- Hyperparameter tuning via Bayesian Optimization

**Why XGBoost Was Selected**

- High predictive performance on structured tabular datasets

- Captures complex, non-linear relationships between CTG features

- Reduces overfitting through ensemble methods

- Robust to noisy or imbalanced data

- Provides feature importance insights for clinical interpretation

### Business Goals

Classify fetal health: Determine whether a fetus is healthy, at risk, or in distress.

Assist healthcare professionals: Enable early detection of fetal distress for timely intervention.

Enhance decision-making: Support clinicians in making accurate, data-driven decisions.

Ensure pregnancy safety: Detect potential fetal issues before they escalate.

**Objectives**

Build a machine learning classification model using CTG measurements

Analyze the importance of features such as baseline value, fetal movement, deceleration types, and variability

Minimize false positives and negatives to ensure safe clinical application

Support real-time fetal health assessment through an interactive web application

### Deployment

The model is deployed using Streamlit, allowing healthcare providers to:

Input real-time CTG measurements

Receive immediate fetal health classification

View probability distribution for Normal, Suspected, and Pathological classes

Use visual insights to support clinical decision-making

Feature alignment between training and deployment is strictly enforced to ensure reliable and consistent predictions.

</details>
