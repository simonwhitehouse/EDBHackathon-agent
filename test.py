from fastapi import FastAPI
from pydantic import BaseModel
import vertexai
from vertexai.generative_models import GenerativeModel

app = FastAPI()

vertexai.init(
    project="edb-hack2026-team19",
    location="us-central1"
)

model = GenerativeModel("gemini-2.5-flash")


# ---------- INPUT ----------
class UserInput(BaseModel):
    income: float
    age: int
    balance: float


# ---------- AGENT 1: Risk ----------
def risk_agent(data):
    prompt = f"""
    Classify user risk as: low, medium, or high.

    Income: {data.income}
    Age: {data.age}
    Balance: {data.balance}

    Return ONLY one word.
    """
    return model.generate_content(prompt).text.strip()


# ---------- AGENT 2: Loan ----------
def loan_agent(risk, data):
    prompt = f"""
    Based on risk level: {risk}

    User income: {data.income}
    User balance: {data.balance}

    Return JSON ONLY:
    {{
      "low": int,
      "medium": int,
      "high": int
    }}
    """
    return model.generate_content(prompt).text


# ---------- API ENDPOINT ----------
@app.post("/analyze")
def analyze(data: UserInput):

    risk = risk_agent(data)

    loan_raw = loan_agent(risk, data)

    return {
        "risk": risk,
        "loan_estimates_raw": loan_raw
    }
