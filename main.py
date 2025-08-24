from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np

app = FastAPI()


model = joblib.load("iris_model.joblib")
class_names = ["setosa", "versicolor", "virginica"]

class IrisFeatures(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

@app.get("/")
def home():
    return {"message": "Iris Species Prediction API is running!"}

@app.post("/predict")
def predict_species(features: IrisFeatures):
    try:
        input_arr = np.array([
            features.sepal_length,
            features.sepal_width,
            features.petal_length,
            features.petal_width
        ]).reshape(1, -1)
        pred = model.predict(input_arr)[0]
        species = class_names[pred]
        return {"predicted_species": species}
    except Exception as e:
        raise HTTPException(status_code=400,detail=str(e))