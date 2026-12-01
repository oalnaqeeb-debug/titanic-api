# Titanic Survival Prediction API

CS 5580 Final Project (bonus part), Omer Khalid.

A REST API made with FastAPI. It receives the information of a passenger, applies the preprocessing
(imputing, one-hot encoding, scaling), uses a Random Forest model that was trained on the Titanic data and
returns if the passenger would have survived.

## Files

| File | What it is |
|---|---|
| `app.py` | FastAPI application with the `/predict` endpoint |
| `model/titanic_pipeline.joblib` | saved scikit-learn Pipeline (preprocessing + model) |
| `requirements.txt` | libraries and versions |
| `Dockerfile` | instructions to build the container |

## Run it with Docker

```
docker build -t titanic-api .
docker run -p 8000:7860 titanic-api
```

Open http://localhost:8000/docs to test the API in the browser, or send a request:

```
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"pclass": 3, "sex": "male", "age": 22, "sibsp": 1, "parch": 0, "fare": 7.25, "embarked": "S"}'
```

Example response:

```
{"prediction": 0, "outcome": "did not survive", "probability_of_survival": 0.0994}
```

## Run it without Docker

```
pip install -r requirements.txt
uvicorn app:app --port 8000
```

## Input values for /predict

| Field | Meaning | Allowed values |
|---|---|---|
| `pclass` | ticket class | 1, 2 or 3 |
| `sex` | sex | "male" or "female" |
| `age` | age in years (optional) | 0 to 120 |
| `sibsp` | siblings / spouses aboard | 0 or more |
| `parch` | parents / children aboard | 0 or more |
| `fare` | ticket price | 0 or more |
| `embarked` | port | "C", "Q" or "S" |

## Deploy to the cloud (Render, free plan)

Render builds the `Dockerfile` and runs the container on a remote server. No credit card is needed for the free plan.

1. Create a free account at https://github.com, then create a new **public** repository (for example `titanic-api`).
2. In the repository click **Add file > Upload files** and upload everything in this folder (`Dockerfile`, `app.py`, `requirements.txt`, `README.md`, `.dockerignore` and the `model` folder with `titanic_pipeline.joblib`). The `Dockerfile` must be in the main folder of the repository. Click **Commit changes**.
3. Create a free account at https://render.com (you can sign in with GitHub).
4. Click **New > Web Service**, connect your GitHub repository, choose **Language: Docker** and **Instance type: Free**, and click **Create Web Service**.
5. Wait 5 to 10 minutes while Render builds the image (the **Logs** tab shows the build). When the status is **Live**, the API is online at `https://<your-service-name>.onrender.com`.
6. Open `https://<your-service-name>.onrender.com/docs` to test `/predict`, or use the curl command above with that URL.

The free plan goes to sleep after 15 minutes without requests, so the first request after a pause can take 30 to 60 seconds.
