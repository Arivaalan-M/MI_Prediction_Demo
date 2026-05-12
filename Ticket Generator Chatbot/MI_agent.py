from langgraph.graph import StateGraph, END
from typing import TypedDict, Optional,List,Dict
import pandas as pd

from tools.servicenow_tools import fetch_tickets_tool, update_ticket_tool
from tools.predict_tool import predict_mi_tool


# ---------------- STATE ----------------

class AgentState(TypedDict):
    df: Optional[pd.DataFrame]
    action: str
    updated_count: int
    mi_count: int
    tickets: List[Dict]


# ---------------- NODES ----------------

def entry_node(state: AgentState):
    return state

def fetch_node(state: AgentState):
    """
    Fetch only unprocessed tickets
    """
    df = fetch_tickets_tool(caller_name="Pavan kalyan",limit=2000)

    # GUARDRAIL: If no tickets are returned, exit early
    if df.empty:
        return {"df": df}

    # Safe column filtering (only keeps columns that actually exist)
    required_cols = ['sys_id', 'description', 'u_aimi_processed']
    available_cols = [col for col in required_cols if col in df.columns]
    df = df[available_cols]

    # Filter only unprocessed tickets (if the column exists)
    if 'u_aimi_processed' in df.columns:
        # Note: Ensure 'yes'/'Yes' matches your ServiceNow dictionary value exactly
        df = df[df['u_aimi_processed'].str.lower() != 'yes'] 

    return {"df": df}




def predict_node(state: AgentState):
    """
    Predict MI using only description
    """
    df = state["df"]

    if df.empty:
        return {"df": df}

    df = predict_mi_tool(df)   # must return dataframe with "prediction" column
    print(df)
    return {"df": df}


def update_node(state: AgentState):
    """
    Update ServiceNow records + return results
    """
    df = state["df"]
    success = 0
    mi_counter = 0

    if df.empty:
        return {
            "updated_count": 0,
            "mi_count": 0,
            "tickets": []
        }

    result_list = []   # 👈 NEW

    for _, row in df.iterrows():

        processed = "Yes"
        mi_predict = "Yes" if row["prediction"] == 1 else "No"

        if row["prediction"] == 1:
            mi_counter += 1

        updated = update_ticket_tool(
            sys_id=row["sys_id"],
            processed=processed,
            mi_predict=mi_predict
        )

        if updated:
            success += 1

        # 👇 COLLECT RESULT FOR UI
        result_list.append({
            "description": row.get("description", ""),
            "prediction": "MI" if row["prediction"] == 1 else "Non-MI"
        })

    return {
        "updated_count": success,
        "mi_count": mi_counter,
        "tickets": result_list   # 👈 IMPORTANT
    }


# ---------------- ROUTING ----------------

def route_from_entry(state: AgentState):

    if state["action"] == "process":
        return "fetch"
    else:
        return END


# ---------------- GRAPH ----------------

builder = StateGraph(AgentState)

builder.add_node("entry", entry_node)
builder.add_node("fetch", fetch_node)
builder.add_node("predict", predict_node)
builder.add_node("update", update_node)

builder.set_entry_point("entry")

builder.add_conditional_edges("entry", route_from_entry)

builder.add_edge("fetch", "predict")
builder.add_edge("predict", "update")
builder.add_edge("update", END)

mi_pred_agent = builder.compile()