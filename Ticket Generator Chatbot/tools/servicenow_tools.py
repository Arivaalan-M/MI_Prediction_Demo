import os
import requests
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

SN_INSTANCE = os.getenv("SERVICENOW_INSTANCE")
USER = os.getenv("SERVICENOW_USER")
PWD = os.getenv("SERVICENOW_PASS")
TABLE_NAME = os.getenv("SERVICENOW_TABLE", "incident")
CALLER_NAME = os.getenv("CALLER_NAME")
HEADERS = {
    "Content-Type": "application/json",
    "Accept": "application/json"
}

def create_ticket_tool(payload: dict) -> dict:
    url = f"{SN_INSTANCE}/api/now/table/{TABLE_NAME}"
    response = requests.post(
        url,
        auth=(USER, PWD),
        headers=HEADERS,
        json=payload
    )
    response.raise_for_status()
    return response.json()["result"]


def fetch_tickets_tool(caller_name: str, limit: int = 20):
    query = f"caller_id.name={caller_name}^u_aimi_processed=No"
    
    url = (
        f"{SN_INSTANCE}/api/now/table/{TABLE_NAME}"
        f"?sysparm_query={query}"
        f"&sysparm_limit={limit}"
    )

    response = requests.get(
        url,
        auth=(USER, PWD),
        headers=HEADERS
    )

    response.raise_for_status()
    return pd.DataFrame(response.json()["result"])

def update_ticket_tool(sys_id: str, processed: str, mi_predict: str):
    url = f"{SN_INSTANCE}/api/now/table/{TABLE_NAME}/{sys_id}"
    payload = {
        "u_aimi_processed": processed,
        "u_ai_ml_predict": mi_predict
    }
    response = requests.put(
        url,
        auth=(USER, PWD),
        headers=HEADERS,
        json=payload
    )
    return response.status_code in [200, 204]