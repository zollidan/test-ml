from fastapi import FastAPI
import joblib
from contextlib import asynccontextmanager
import pandas as pd
from pydantic import BaseModel


class InfoRequest(BaseModel):
    air_temperature: float
    process_temperature: float
    rotational_speed: float
    torque: float
    tool_wear: float
    type_h: float
    type_l: float
    type_m: float


model = None


@asynccontextmanager
async def lifespan(app):
    global model
    model = joblib.load("model.pkl")
    yield


app = FastAPI(lifespan=lifespan)


@app.post("/predict")
async def predict(r: InfoRequest):
    new_data = pd.DataFrame(
        [
            {
                "Air temperature": r.air_temperature,
                "Process temperature": r.process_temperature,
                "Rotational speed": r.rotational_speed,
                "Torque": r.torque,
                "Tool wear": r.tool_wear,
                "Type_H": r.type_h,
                "Type_L": r.type_l,
                "Type_M": r.type_m,
            }
        ]
    )

    proba = model.predict_proba(new_data)[0][1]
    return {"chance": float(proba), "alert": bool(proba >= 0.05)}
