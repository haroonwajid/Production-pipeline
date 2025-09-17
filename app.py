from fastapi import FastAPI
import joblib
import numpy as np
import os
import time

app = FastAPI()


def get_model_and_version():
    model_path = os.getenv("MODEL_PATH", "model_v1.pkl")
    model = joblib.load(model_path)
    return model, model_path


@app.get("/")
def home():
    _, model_path = get_model_and_version()
    return {"message": f"ML Model API running, version {model_path}"}


@app.post("/predict")
def predict(features: list):
    start_time = time.time()
    try:
        model, model_path = get_model_and_version()
        prediction = model.predict([np.array(features)])
        latency = round(time.time() - start_time, 4)
        return {"prediction": int(prediction[0]), "version": model_path, "latency": latency}
    except Exception as e:
        return {"error": str(e)}
