# ClaimRiskIQ - Healthcare Claims Denial Predictive Analytics

## Project Overview

End-to-end Machine Learning proof of concept for
predicting healthcare claim denial risks before submission.

## Features

- Healthcare claims predictive analytics
- Seven ML classification algorithms evaluated
- Model selection and threshold optimization
- Individual claim denial prediction
- Bulk CSV prediction
- Model performance dashboard
- REST API integration

## Architecture

Streamlit Frontend
    -> FastAPI REST API
    -> Serialized ML Pipeline
    -> Naive Bayes Prediction

## Model Performance

| Metric | Held-out Test Result |
|---|---|
| Accuracy | 77.13% |
| Precision | 41.97% |
| Recall | 73.13% |
| F1 Score | 53.33% |
| ROC-AUC | 79.06% |
| Threshold | 0.45 |

## Algorithms Evaluated

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Gradient Boosting
5. K-Nearest Neighbors
6. Naive Bayes
7. Support Vector Machine

## Technology Stack

Python, Pandas, NumPy, Scikit-learn, Joblib,
FastAPI, Uvicorn, Pydantic, Streamlit.

## Installation

pip install -r requirements.txt

## Start Backend

python -m uvicorn backend:app --host 127.0.0.1 --port 8000

## Start Frontend

python -m streamlit run frontend.py --server.address 127.0.0.1 --server.port 8501

## Application URL

http://127.0.0.1:8501

## API Documentation

http://127.0.0.1:8000/docs

## Disclaimer

This project uses synthetic healthcare claims data.
It is a locally deployed ML proof of concept,
not a validated enterprise production system.
Predictions are advisory and require human review.