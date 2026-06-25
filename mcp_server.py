import os
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from main import analyze, UserInput, validation_agent, bigquery_credit_score_agent, scenario_agent


mcp = FastMCP(
    "Simon Said MCP",
    stateless_http=True,
    json_response=True,
    transport_security=TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=[
            "localhost:*",
            "127.0.0.1:*",
            "simon-said-mcp-543612849103.us-central1.run.app:*"
        ],
        allowed_origins=[
            "http://localhost:*",
            "http://127.0.0.1:*",
            "https://simon-said-mcp-543612849103.us-central1.run.app"
        ],
    ),
)


@mcp.tool()
def analyze_customer(income: float, age: int, balance: float) -> dict:
    """Analyse a customer using BigQuery ML and Vertex AI."""
    return analyze(UserInput(income=income, age=age, balance=balance))


@mcp.tool()
def predict_credit_risk(income: float, age: int, balance: float) -> dict:
    """Return BigQuery ML credit-risk prediction only."""
    profile = validation_agent(UserInput(income=income, age=age, balance=balance))
    return bigquery_credit_score_agent(profile)


@mcp.tool()
def simulate_improvement(income: float, age: int, balance: float) -> dict:
    """Simulate how improved income/savings could improve borrowing position."""
    profile = validation_agent(UserInput(income=income, age=age, balance=balance))
    return scenario_agent(profile)


if __name__ == "__main__":
    mcp.settings.host = "0.0.0.0"
    mcp.settings.port = int(os.environ.get("PORT", "8080"))
    mcp.settings.streamable_http_path = "/mcp"
    mcp.run(transport="streamable-http")