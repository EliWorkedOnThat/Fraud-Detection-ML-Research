#Imports
from datetime import datetime
from typing import Literal
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
import Engine
import Engine1
from model_store import load_model

#Initialise
app = FastAPI()

#Load each saved model once at startup instead of on every request, skip any that haven't been trained yet
MODELS = {}
for key, name, predict in [("hgb", "fraud_model", Engine.predict_fraud), ("rf", Engine1.MODEL_NAME, Engine1.predict_fraud)]:
    try:
        MODELS[key] = (load_model(name=name), predict)
    except FileNotFoundError:
        print(f"No saved {name} model, run its Engine script to use it")

#Columns that can be blank (in store purchases have no IP/CVV, first purchases have no history), pandas needs them as floats so blanks become NaN
NULLABLE_NUMBER_COLS = ["is_new_device", "hours_since_last_txn", "travel_speed_kmh", "avg_amount_30d"]

#One transaction as the HTML form sends it, same columns as transactions.csv minus the IDs and is_fraud
#Pydantic rejects anything that doesn't fit with a 422 error before it reaches the model
class Transaction(BaseModel):
    timestamp: datetime
    account_age_days: int = Field(ge=0)
    home_country: str = Field(min_length=2, max_length=2)
    amount: float = Field(gt=0)
    merchant_category: Literal["atm_withdrawal", "electronics", "entertainment", "gas", "gift_cards", "grocery",
                               "home_improvement", "jewelry", "pharmacy", "restaurant", "retail", "subscription", "travel"]
    mcc: int | None = Field(default=None, ge=0, le=9999) #4 digit merchant category code, None if unknown
    channel: Literal["online", "in_store", "atm"]
    card_present: Literal[0, 1]
    entry_mode: Literal["chip", "contactless", "ecommerce", "manual", "swipe"]
    device_type: Literal["atm", "desktop", "mobile", "pos_terminal"]
    is_new_device: Literal[0, 1] | None = None #Online only
    ip_country: str | None = Field(default=None, min_length=2, max_length=2) #Online only
    txn_country: str = Field(min_length=2, max_length=2)
    distance_from_home_km: float = Field(ge=0)
    hours_since_last_txn: float | None = Field(default=None, ge=0) #None for a customer's first transaction
    travel_speed_kmh: float | None = Field(default=None, ge=0) #Speed needed to get here from the last transaction, None for the first one
    txn_count_1h: int = Field(ge=0)
    txn_count_24h: int = Field(ge=0)
    avg_amount_30d: float | None = Field(default=None, gt=0) #None if nothing was spent in the last 30 days
    is_new_merchant: Literal[0, 1]
    cvv_match: Literal["Y", "N"] | None = None #Online only
    avs_match: Literal["Y", "N"] | None = None #Online only
    failed_attempts_24h: int = Field(ge=0)

#Endpoints
@app.get("/")
async def root():
    return FileResponse("index.html")

@app.get("/style.css")
async def style():
    return FileResponse("style.css")

#Score one transaction, ?model=rf picks the Random Forest instead of the default HistGradientBoosting
#Plain def (not async) so FastAPI runs the CPU heavy prediction in a thread and doesn't block other requests
@app.post("/submit")
def submit(transaction: Transaction, model: Literal["hgb", "rf"] = "hgb"):
    if model not in MODELS:
        raise HTTPException(status_code=503, detail=f"The {model} model hasn't been trained yet")
    bundle, predict = MODELS[model]

    df = pd.DataFrame([transaction.model_dump()]) #One row DataFrame, the same shape predict_fraud gets from the CSV
    df = df.astype({col: "float64" for col in NULLABLE_NUMBER_COLS})
    probability = float(predict(bundle, df)[0])

    return {
        "fraud_probability": probability,
        "is_fraud": probability >= 0.5, #Same 50% cutoff the model's predict() uses
        "model": model,
        "trained_at": bundle["trained_at"],
        "metrics": bundle["metrics"],
    }
