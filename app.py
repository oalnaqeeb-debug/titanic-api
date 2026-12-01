from pathlib import Path
from typing import Literal, Optional

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

# the saved model is a full sklearn Pipeline (preprocessing + classifier)
MODEL_PATH = Path(__file__).parent / "model" / "titanic_pipeline.joblib"
model = joblib.load(MODEL_PATH)

app = FastAPI(
    title="Titanic Survival Prediction API",
    description="CS 5580 Final Project (bonus). Send the information of a passenger to /predict "
                "and the model returns if the passenger would have survived.",
    version="1.0",
)


class Passenger(BaseModel):
    pclass: Literal[1, 2, 3] = Field(..., description="Ticket class (1 = first, 2 = second, 3 = third)")
    sex: Literal["male", "female"]
    age: Optional[float] = Field(None, ge=0, le=120, description="Age in years (can be left empty)")
    sibsp: int = Field(0, ge=0, description="Number of siblings or spouses aboard")
    parch: int = Field(0, ge=0, description="Number of parents or children aboard")
    fare: float = Field(..., ge=0, description="Ticket price in pounds")
    embarked: Literal["C", "Q", "S"] = Field(..., description="Port: C = Cherbourg, Q = Queenstown, S = Southampton")

    model_config = {
        "json_schema_extra": {
            "example": {"pclass": 3, "sex": "male", "age": 22, "sibsp": 1,
                        "parch": 0, "fare": 7.25, "embarked": "S"}
        }
    }


@app.get("/")
def home():
    return {"message": "Titanic survival prediction API. Use POST /predict or open /docs to try it."}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(passenger: Passenger):
    # 1. put the input into a one-row DataFrame
    row = pd.DataFrame([passenger.model_dump()])
    row["age"] = row["age"].astype("float64")      # an empty age becomes NaN, the pipeline imputes it
    # 2. the pipeline applies the preprocessing (imputing, one-hot encoding, scaling) and predicts
    prediction = int(model.predict(row)[0])
    response = {
        "prediction": prediction,
        "outcome": "survived" if prediction == 1 else "did not survive",
    }
    if hasattr(model, "predict_proba"):
        response["probability_of_survival"] = round(float(model.predict_proba(row)[0][1]), 4)
    return response
