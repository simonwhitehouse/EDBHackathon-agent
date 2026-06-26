import os

from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings

from main import (
    analyze,
    UserInput,
    validation_agent,
    bigquery_credit_score_agent,
    scenario_agent,
)


CLOUD_RUN_HOST = "simon-said-mcp-543612849103.us-central1.run.app"

mcp = FastMCP(
    "Simon Said MCP",
    stateless_http=True,
    json_response=True,
    transport_security=TransportSecuritySettings(
        enable_dns_rebinding_protection=False,
        allowed_hosts=[
            "localhost",
            "localhost:*",
            "127.0.0.1",
            "127.0.0.1:*",
            CLOUD_RUN_HOST,
            f"{CLOUD_RUN_HOST}:*",
        ],
        allowed_origins=[
            "http://localhost:6274",
            "http://127.0.0.1:6274",
            "http://localhost:*",
            "http://127.0.0.1:*",
            f"https://{CLOUD_RUN_HOST}",
        ],
    ),
)


@mcp.tool()
def analyze_customer(income: float, age: int, balance: float) -> dict:
    return analyze(UserInput(income=income, age=age, balance=balance))


@mcp.tool()
def predict_credit_risk(income: float, age: int, balance: float) -> dict:
    profile = validation_agent(UserInput(income=income, age=age, balance=balance))
    return bigquery_credit_score_agent(profile)


@mcp.tool()
def simulate_improvement(income: float, age: int, balance: float) -> dict:
    profile = validation_agent(UserInput(income=income, age=age, balance=balance))
    return scenario_agent(profile)


if __name__ == "__main__":
    mcp.settings.host = "0.0.0.0"
    mcp.settings.port = int(os.environ.get("PORT", "8080"))
    mcp.settings.streamable_http_path = "/mcp"

    mcp.run(transport="streamable-http")
