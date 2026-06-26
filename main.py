from fastapi import FastAPI
from pydantic import BaseModel
import vertexai
from vertexai.generative_models import GenerativeModel
from google.cloud import bigquery
import json
import re

PROJECT_ID = "edb-hack2026-team19"
LOCATION = "us-central1"
BQ_MODEL = "`edb-hack2026-team19.lendguard_ai.credit_risk_model`"

app = FastAPI()

vertexai.init(project=PROJECT_ID, location=LOCATION)
model = GenerativeModel("gemini-2.5-flash")
bq_client = bigquery.Client(project=PROJECT_ID)


class UserInput(BaseModel):
    income: float
    age: int
    balance: float


class ChatInput(BaseModel):
    message: str
    income: float = 75000
    age: int = 35
    balance: float = 15000


@app.get("/")
def root():
    return {"status": "Simon Said running with BigQuery ML + Vertex AI"}


def clean_json(text):
    cleaned = re.sub(r"```json|```", "", text).strip()
    try:
        return json.loads(cleaned)
    except:
        return {"raw": cleaned}


def call_vertex_agent(agent_name: str, prompt: str):
    full_prompt = f"""
You are the {agent_name} in Simon Said, an AI financial coaching system.

Rules:
- Return ONLY valid JSON
- No markdown
- No backticks
- Use GBP (£)
- Be conservative
- Do not guarantee approval
- Do not claim to be a regulated financial adviser
- Do not change calculated numbers unless asked to explain them

{prompt}
"""
    response = model.generate_content(full_prompt)
    return clean_json(response.text)


def validation_agent(data: UserInput):
    return {
        "income": max(data.income, 0),
        "age": max(int(data.age), 18),
        "balance": max(data.balance, 0),
    }


def affordability_agent(profile):
    monthly_income = profile["income"] / 12
    safe_monthly_payment = monthly_income * 0.18
    estimated_capacity = safe_monthly_payment * 36
    savings_support = min(profile["balance"] * 0.25, 7500)

    return {
        "monthly_income": round(monthly_income),
        "safe_monthly_payment": round(safe_monthly_payment),
        "estimated_capacity": round(estimated_capacity + savings_support),
        "affordability_summary": "Calculated using conservative affordability guardrails.",
    }


def bigquery_credit_score_agent(profile):
    query = f"""
    SELECT
      predicted_risk_label,
      predicted_risk_label_probs
    FROM ML.PREDICT(
      MODEL {BQ_MODEL},
      (
        SELECT
          @income AS income,
          @age AS age,
          @balance AS balance
      )
    )
    """

    job_config = bigquery.QueryJobConfig(
        query_parameters=[
            bigquery.ScalarQueryParameter("income", "INT64", int(profile["income"])),
            bigquery.ScalarQueryParameter("age", "INT64", int(profile["age"])),
            bigquery.ScalarQueryParameter("balance", "INT64", int(profile["balance"])),
        ]
    )

    rows = list(bq_client.query(query, job_config=job_config).result())
    row = rows[0]

    predicted_label = row["predicted_risk_label"]

    probs = {
        item["label"]: float(item["prob"])
        for item in row["predicted_risk_label_probs"]
    }

    confidence = probs.get(predicted_label, 0.0)

    if predicted_label == "low":
        risk_score = 70 + int(confidence * 30)
    elif predicted_label == "medium":
        risk_score = 40 + int(confidence * 29)
    else:
        risk_score = int(confidence * 39)

    risk_score = max(0, min(risk_score, 100))

    return {
        "risk": predicted_label,
        "risk_score": risk_score,
        "model_confidence": round(confidence, 3),
        "model_probabilities": probs,
        "source": "BigQuery ML custom model",
    }


def loan_recommendation_agent(profile, affordability, risk):
    capacity = affordability["estimated_capacity"]

    if risk["risk"] == "low":
        max_loan = capacity * 1.0
    elif risk["risk"] == "medium":
        max_loan = capacity * 0.7
    else:
        max_loan = capacity * 0.4

    max_loan = round(max_loan)

    loans = {
        "low": round(max_loan * 0.5),
        "medium": round(max_loan * 0.75),
        "high": max_loan,
    }

    prompt = f"""
Review this guarded loan recommendation.

Profile:
{profile}

Affordability:
{affordability}

BigQuery ML risk:
{risk}

Calculated loan estimates:
{loans}

Return JSON:
{{
  "recommended_band": "low",
  "recommendation_reason": "short reason"
}}
"""
    vertex_response = call_vertex_agent("Loan Recommendation Agent", prompt)

    return {
        "loan_estimates": loans,
        "recommended_band": vertex_response.get("recommended_band", "medium"),
        "recommendation_reason": vertex_response.get(
            "recommendation_reason",
            "Recommendation generated using BigQuery ML risk prediction and affordability guardrails.",
        ),
    }


def explainability_agent(profile, affordability, risk, loan):
    prompt = f"""
Explain the decision in plain English.

Profile:
{profile}

Affordability:
{affordability}

Risk prediction:
{risk}

Loan Recommendation:
{loan}

Return JSON:
{{
  "explanation": "short explanation"
}}
"""
    return call_vertex_agent("Explainability Agent", prompt)


def financial_coach_agent(profile, affordability, risk, loan):
    prompt = f"""
Give personalised financial coaching advice.

Profile:
{profile}

Affordability:
{affordability}

Risk prediction:
{risk}

Loan Recommendation:
{loan}

Return JSON:
{{
  "coach_tip": "one practical tip",
  "next_best_action": "one clear next step"
}}
"""
    return call_vertex_agent("Financial Coach Agent", prompt)


def scenario_agent(profile):
    improved_profile = {
        "income": profile["income"] + 5000,
        "age": profile["age"],
        "balance": profile["balance"] + 3000,
    }

    improved_affordability = affordability_agent(improved_profile)
    improved_risk = bigquery_credit_score_agent(improved_profile)
    improved_loan = loan_recommendation_agent(
        improved_profile,
        improved_affordability,
        improved_risk,
    )

    prompt = f"""
Explain this improved scenario.

Original profile:
{profile}

Improved profile:
{improved_profile}

Improved risk from BigQuery ML:
{improved_risk}

Improved loan:
{improved_loan}

Return JSON:
{{
  "scenario": "short scenario description",
  "projected_improvement": "short explanation"
}}
"""
    scenario_text = call_vertex_agent("Scenario Simulator Agent", prompt)

    return {
        "scenario": scenario_text.get(
            "scenario",
            "If income increased by £5,000 and savings increased by £3,000.",
        ),
        "projected_risk": improved_risk["risk"],
        "projected_score": improved_risk["risk_score"],
        "projected_loan_estimates": improved_loan["loan_estimates"],
        "projected_improvement": scenario_text.get(
            "projected_improvement",
            "The customer would have a stronger affordability profile.",
        ),
    }


def chat_agent(chat: ChatInput):
    profile = validation_agent(
        UserInput(
            income=chat.income,
            age=chat.age,
            balance=chat.balance,
        )
    )

    affordability = affordability_agent(profile)
    risk = bigquery_credit_score_agent(profile)
    loan = loan_recommendation_agent(profile, affordability, risk)

    prompt = f"""
You are Simon Said, a friendly AI financial coach inside a banking app.

The customer asked:
"{chat.message}"

Customer profile:
{profile}

Affordability:
{affordability}

Risk:
{risk}

Loan recommendation:
{loan}

Answer conversationally in plain English.

Rules:
- Use GBP (£)
- Be helpful and encouraging
- Do not say you are a financial adviser
- Do not guarantee approval
- Keep answer under 120 words
"""

    response = model.generate_content(prompt)

    return {
        "reply": response.text.strip(),
        "risk": risk,
        "loan_recommendation": loan,
    }


@app.post("/analyze")
def analyze(data: UserInput):
    profile = validation_agent(data)

    affordability = affordability_agent(profile)
    risk = bigquery_credit_score_agent(profile)
    loan = loan_recommendation_agent(profile, affordability, risk)
    explanation = explainability_agent(profile, affordability, risk, loan)
    coaching = financial_coach_agent(profile, affordability, risk, loan)
    scenario = scenario_agent(profile)

    return {
        "profile": profile,
        "affordability": affordability,
        "risk": risk,
        "loan_recommendation": loan,
        "explanation": explanation,
        "coaching": coaching,
        "scenario": scenario,
    }


@app.post("/chat")
def chat(chat: ChatInput):
    return chat_agent(chat)