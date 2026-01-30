from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Literal
import pandas as pd
from sklearn.linear_model import LogisticRegression
import joblib
import os

# ---------------------- FastAPI Setup ----------------------
app = FastAPI(
    title="EduRetain Pro API",
    description="API for Student Dropout Risk Prediction using Logistic Regression.",
    version="1.0.0"
)

# ✅ Enable CORS (VERY IMPORTANT for frontend connection)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------- Data Model ----------------------
class StudentData(BaseModel):
    attendance: float = Field(..., ge=0, le=100)
    grade: float = Field(..., ge=0, le=100)
    leetcode: float = Field(..., ge=0, le=100)
    seminar: Literal["pass", "fail"]
    assignments: str
    internalMarks: str
    family_support: Literal["High", "Low"]
    financial_aid: int = Field(..., ge=0, le=1)
    internet_access: int = Field(..., ge=0, le=1)
    extracurricular_activities: Literal["High Involvement", "Low Involvement"]
    commute_time: int = Field(..., ge=0)
    mental_health_status: Literal["Good", "Moderate", "Poor"]
    history_of_arrears: int = Field(..., ge=0)

# ---------------------- Model Setup ----------------------
MODEL_FILE_PATH = "dropout_model.pkl"

def train_and_save_model():
    print("Model not found. Training a new model...")
    data = {
        'attendance': [95, 80, 60, 50, 88],
        'grade': [90, 70, 55, 40, 82],
        'leetcode': [80, 50, 20, 10, 75],
        'seminar_pass': [1, 1, 0, 0, 1],
        'assignments_completed': [5, 4, 2, 1, 5],
        'internal_avg': [85, 65, 50, 45, 80],
        'family_support_High': [1, 1, 0, 0, 1],
        'financial_aid': [0, 1, 0, 1, 0],
        'internet_access': [1, 1, 0, 0, 1],
        'extracurricular_High': [1, 0, 0, 0, 1],
        'commute_time': [15, 45, 90, 120, 20],
        'mental_health_Good': [1, 0, 0, 0, 1],
        'mental_health_Moderate': [0, 1, 1, 0, 0],
        'history_of_arrears': [0, 1, 2, 3, 0],
        'risk_label': [0, 0, 1, 1, 0]
    }
    df = pd.DataFrame(data)
    X = df.drop('risk_label', axis=1)
    y = df['risk_label']
    model = LogisticRegression(random_state=42)
    model.fit(X, y)
    joblib.dump(model, MODEL_FILE_PATH)
    print("Model trained & saved.")
    return model

# Load model
if os.path.exists(MODEL_FILE_PATH):
    print("Loading pre-trained model...")
    model = joblib.load(MODEL_FILE_PATH)
else:
    model = train_and_save_model()

# ---------------------- Feature Setup ----------------------
MODEL_FEATURES = [
    'attendance', 'grade', 'leetcode', 'seminar_pass', 'assignments_completed',
    'internal_avg', 'family_support_High', 'financial_aid', 'internet_access',
    'extracurricular_High', 'commute_time', 'mental_health_Good',
    'mental_health_Moderate', 'history_of_arrears'
]

# ---------------------- Helper Function ----------------------
def preprocess_data(data: StudentData):
    assignments_completed = sum(int(x) for x in data.assignments.split(","))
    internal_marks_list = [int(x) for x in data.internalMarks.split(",")]
    internal_avg = sum(internal_marks_list) / len(internal_marks_list)

    input_data = {
        'attendance': data.attendance,
        'grade': data.grade,
        'leetcode': data.leetcode,
        'seminar_pass': 1 if data.seminar == "pass" else 0,
        'assignments_completed': assignments_completed,
        'internal_avg': internal_avg,
        'family_support_High': 1 if data.family_support == "High" else 0,
        'financial_aid': data.financial_aid,
        'internet_access': data.internet_access,
        'extracurricular_High': 1 if data.extracurricular_activities == "High Involvement" else 0,
        'commute_time': data.commute_time,
        'mental_health_Good': 1 if data.mental_health_status == "Good" else 0,
        'mental_health_Moderate': 1 if data.mental_health_status == "Moderate" else 0,
        'history_of_arrears': data.history_of_arrears
    }

    return pd.DataFrame([input_data])[MODEL_FEATURES]

# ---------------------- Endpoints ----------------------
@app.post("/predict")
async def predict_risk(data: StudentData):
    try:
        features = preprocess_data(data)
        prediction = model.predict(features)[0]
        probability = model.predict_proba(features)[0][1]

        risk_level = "High" if prediction == 1 else "Low"
        confidence = probability if prediction == 1 else (1 - probability)

        return {
            "prediction": {
                "risk_level": risk_level,
                "confidence": round(confidence, 4)
            }
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict_and_store")
async def predict_and_store(data: StudentData):
    try:
        response = await predict_risk(data)
        result = response["prediction"]

        df = pd.DataFrame([result])
        file_exists = os.path.isfile("predictions.csv")
        df.to_csv("predictions.csv", mode="a", header=not file_exists, index=False)

        return {"prediction": result}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
