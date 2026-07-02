import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# 1. Initialize FastAPI Application
app = FastAPI(title="Employee Burnout Prediction API")

# Enable CORS to prevent Streamlit from being blocked by the browser
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 2. Load Model and All Preprocessing Artifacts
try:
    artifacts = joblib.load('burnout_pipeline_artifacts.joblib')
    model = artifacts['model']
    num_imputer = artifacts['num_imputer']
    cat_imputer = artifacts['cat_imputer']
    encoder = artifacts['encoder']
    scaler = artifacts['scaler']
    print("✅ Backend model and prediction pipeline loaded successfully!")
except Exception as e:
    print(f"❌ Model loading failed: {e}")

# 3. Define the Incoming Data Schema from Frontend
class EmployeeData(BaseModel):
    Gender: str
    Company_Type: str
    WFH_Setup_Available: str
    Designation: float
    Resource_Allocation: float
    Mental_Fatigue_Score: float
    Joining_Year: int
    Joining_Month: int
    Days_In_Company: int

@app.get("/")
def home():
    return {"status": "healthy", "message": "Burnout Prediction API is running!"}

# 4. Core Prediction API Endpoint
@app.post("/predict")
def predict_burnout(data: EmployeeData):
    # Convert incoming JSON data into a single-row pandas DataFrame
    # ✅ 修复位置：移除了误输入的 uvicorn 命令，恢复了正常的字典闭合
    raw_input_df = pd.DataFrame([{
        'Designation': data.Designation,
        'Resource Allocation': data.Resource_Allocation,
        'Mental Fatigue Score': data.Mental_Fatigue_Score,
        'Joining_Year': data.Joining_Year,
        'Joining_Month': data.Joining_Month,
        'Days_In_Company': data.Days_In_Company,
        'Gender': data.Gender,
        'Company Type': data.Company_Type,
        'WFH Setup Available': data.WFH_Setup_Available
    }])
    
    num_cols = ['Designation', 'Resource Allocation', 'Mental Fatigue Score', 'Joining_Year', 'Joining_Month', 'Days_In_Company']
    cat_cols = ['Gender', 'Company Type', 'WFH Setup Available']
    
    # Strictly execute the same preprocessing pipeline as in Google Colab
    raw_input_df[num_cols] = num_imputer.transform(raw_input_df[num_cols])
    raw_input_df[cat_cols] = cat_imputer.transform(raw_input_df[cat_cols])
    
    cat_encoded = encoder.transform(raw_input_df[cat_cols])
    encoded_cat_cols = encoder.get_feature_names_out(cat_cols)
    cat_df = pd.DataFrame(cat_encoded, columns=encoded_cat_cols)
    
    processed_df = pd.concat([raw_input_df[num_cols].reset_index(drop=True), cat_df], axis=1)
    scaled_features = scaler.transform(processed_df)
    
    # Model inference
    prediction = model.predict(scaled_features)[0]
    
    return {"burn_rate": float(prediction)}