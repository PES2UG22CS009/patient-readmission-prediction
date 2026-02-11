# 🏥 Patient Readmission Prediction System

## 1. Project Overview

The **Patient Readmission Prediction System** is a Machine
Learning--based API service designed to predict whether a patient is
likely to be readmitted to a hospital after discharge. Early prediction
helps hospitals identify high-risk patients and take preventive actions
to reduce readmission rates.

This project focuses on building a **production-ready ML system**,
including model training, API deployment, automated testing,
containerization, and CI/CD automation.

The system exposes REST APIs that accept patient-related information and
return a prediction indicating the likelihood of readmission.

------------------------------------------------------------------------

## 2. Problem Statement

Hospital readmissions increase healthcare costs and indicate potential
gaps in patient care. Predicting readmission risk helps healthcare
providers:

-   Improve patient monitoring after discharge
-   Reduce unnecessary hospital admissions
-   Optimize hospital resource utilization
-   Improve overall healthcare quality

The goal of this project is to build a machine learning model that
predicts whether a patient will be readmitted within a defined period
(e.g., 30 days).

------------------------------------------------------------------------

## 3. Machine Learning Approach

### Problem Type

Binary Classification

### Output

-   `0` → No Readmission Expected
-   `1` → Readmission Likely

### Algorithms Used

-   Logistic Regression / Random Forest (Scikit-learn)

### Model Workflow

1.  Data preprocessing
2.  Feature scaling and encoding
3.  Model training
4.  Model persistence using joblib
5.  Prediction via API

------------------------------------------------------------------------

## 4. System Architecture

    Client Request
          ↓
    FastAPI Application
          ↓
    Input Validation (Pydantic)
          ↓
    Preprocessing Pipeline
          ↓
    Trained ML Model
          ↓
    Prediction Response (0 or 1)

------------------------------------------------------------------------

## 5. API Endpoints

### Health Endpoint

**GET /health**

Used to verify that the API service is running.

Response:

``` json
{
  "status": "ok"
}
```

------------------------------------------------------------------------

### Prediction Endpoint

**POST /predict**

Accepts patient details and returns prediction.

Example Request:

``` json
{
  "age": 65,
  "length_of_stay": 7,
  "previous_admissions": 2,
  "medication_count": 5
}
```

Example Response:

``` json
{
  "readmission_prediction": 1,
  "risk_probability": 0.82
}
```

------------------------------------------------------------------------

## 6. Project Structure

    patient-readmission-api/
    │
    ├── app/
    │   ├── main.py
    │   ├── schema.py
    │   └── predictor.py
    │
    ├── model/
    │   ├── train.py
    │   ├── model.pkl
    │   └── preprocessing.pkl
    │
    ├── tests/
    │   ├── test_api.py
    │   └── test_model.py
    │
    ├── Dockerfile
    ├── requirements.txt
    ├── README.md
    └── .github/workflows/ci.yml

------------------------------------------------------------------------

## 7. Testing Strategy

The project includes:

-   Unit tests for API endpoints
-   Unit tests for model predictions
-   Edge case testing for invalid inputs
-   Automated testing using pytest

Minimum coverage requirement: **80%**

------------------------------------------------------------------------

## 8. Dockerization

The application is containerized using Docker.

The container: - Starts API automatically - Exposes required port -
Includes all dependencies - Can run using:

``` bash
docker run -p 8000:8000 <image-name>
```

------------------------------------------------------------------------

## 9. CI/CD Pipeline

GitHub Actions pipeline automatically performs:

-   PEP8 code style validation (flake8)
-   Security scanning (bandit)
-   Unit testing with coverage
-   Docker image build and push to Docker Hub

------------------------------------------------------------------------

## 10. Expected Outcome

The final system provides a scalable and production-ready ML API capable
of predicting patient readmission risk through standardized REST
endpoints.


## 11. Curl Commands for API Testing

Health Check Endpoint
This endpoint verifies that the API service is running correctly.

``` bash
curl -X GET http://localhost:8000/health
```

Expected Response:

{
  "status": "ok"
}

Prediction Endpoint
This endpoint accepts patient details and returns the readmission prediction.

``` bash
curl -X POST http://localhost:8000/predict \
-H "Content-Type: application/json" \
-d '{
  "age": 65,
  "length_of_stay": 7,
  "previous_admissions": 2,
  "medication_count": 5
}'
```

Expected Response:

{
  "readmission_prediction": 1,
  "risk_probability": 0.82
}