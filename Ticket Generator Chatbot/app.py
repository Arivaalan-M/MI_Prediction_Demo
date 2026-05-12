from flask import Flask, render_template, request, redirect, session, jsonify
from dotenv import load_dotenv
import os
import requests
import re, json
from langchain_community.llms import Ollama
from langchain_core.prompts import PromptTemplate
from MI_agent import mi_pred_agent 
import pandas as pd
from insights_generator import generate_mi_insights

load_dotenv()
app = Flask(__name__)
app.secret_key = "supersecretkey"

# ServiceNow credentials
SERVICENOW_INSTANCE = os.getenv("SERVICENOW_INSTANCE")
SERVICENOW_USER = os.getenv("SERVICENOW_USER")
SERVICENOW_PASS = os.getenv("SERVICENOW_PASS")
SERVICENOW_TABLE = os.getenv("SERVICENOW_TABLE", "incident")
CALLER_ID = os.getenv("CALLER_ID", "Giridharan")

# Initialize LLM
llm = Ollama(model="llama3.2")

# UPDATED PROMPT: Now acts as a gatekeeper to validate the issue first
# prompt_template = """
# You are the finest ServiceNow ticket creation assistant.
# First, evaluate if the user's short description is a valid IT or service issue. 
# Ignore simple greetings (e.g., "hi", "hello"), casual conversation, or gibberish.

# If it is NOT a valid IT/service issue, output a strictly valid JSON with:
# - is_valid_issue: false
# - response_message: a polite message asking the user to describe their IT issue or request properly.

# If it IS a valid issue, output a strictly valid JSON with:
# - is_valid_issue: true
# - description: detailed and comprehensive ticket description
# - impact: 1 (high) to 3 (low)
# - urgency: 1 (high) to 3 (low)
# - priority: 1 (critical) to 4 (low)
# - category: e.g., inquiry, software, hardware, access, network
# - contact_type: e.g., email, phone, chat
# - keywords: relevant keywords summarizing the issue

# Short Description: "{short_desc}"
# Return strictly JSON only. Do not include any text outside the JSON block.
# """


#stats code
import json
import os
from datetime import datetime

STATS_FILE = "stats.json"


def load_stats():
    if os.path.exists(STATS_FILE):
        with open(STATS_FILE, "r") as f:
            return json.load(f)
    return {
        "total_injected": 0,
        "monitor_injected": 0,
        "chatbot_injected": 0,
        "total_scanned": 0,
        "total_mi_predicted": 0,
        "last_updated": ""
    }


def save_stats(stats):
    with open(STATS_FILE, "w") as f:
        json.dump(stats, f, indent=4)


def update_stats(injected=0, scanned=0, mi_predicted=0, source=None):
    stats = load_stats()

    # Total
    stats["total_injected"] += injected
    stats["total_scanned"] += scanned
    stats["total_mi_predicted"] += mi_predicted

    # Source-specific
    if source == "monitor":
        stats["monitor_injected"] += injected
    elif source == "chatbot":
        stats["chatbot_injected"] += injected

    stats["last_updated"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    save_stats(stats)
#stats code end

def parse_llm_json(output):
    output = re.sub(r"```json|```", "", output, flags=re.IGNORECASE)
    match = re.search(r"\{.*\}", output, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except:
            return {}
    return {}

def get_ticket_fields(short_desc):
    prompt = PromptTemplate(input_variables=["short_desc"], template=prompt_template)
    output = llm.invoke(prompt.format(short_desc=short_desc))
    return parse_llm_json(output)

def create_servicenow_ticket(short_desc, fields):
    url = f"{SERVICENOW_INSTANCE}/api/now/table/{SERVICENOW_TABLE}"
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    payload = {
        "short_description": short_desc,
        "description": fields.get("description", short_desc),
        "u_aimi_processed": "no", # Assuming backend values are lowercase
        "u_ai_ml_predict": "no",
        "caller_id": CALLER_ID
    }
    resp = requests.post(url, auth=(SERVICENOW_USER, SERVICENOW_PASS),
                         headers=headers, json=payload)
    return resp.json()

@app.route("/", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")
        # Simple authentication for demo
        if username == "palanisamy" and password == "password":
            session["user"] = username
            return redirect("/chat")
    return render_template("login.html")

@app.route("/chat")
def chat():
    if "user" not in session:
        return redirect("/")
    return render_template("chat.html")

@app.route("/send_message", methods=["POST"])
def send_message():
    data = request.json
    user_msg = data.get("message")
    
    # Generate ticket fields
    fields = get_ticket_fields(user_msg)
    
    # ❌ If not valid issue → no stats update
    if not fields.get("is_valid_issue", False):
        reply_msg = fields.get(
            "response_message",
            "Please describe a valid IT issue or request so I can assist you."
        )
        return jsonify({"reply": reply_msg})

    # Create ServiceNow ticket
    ticket = create_servicenow_ticket(user_msg, fields)
    print("Ticket Creation Response:", ticket)  # Debug log
    # Extract ticket ID safely
    ticket_id = ticket.get('result', {}).get('number')

    # UPDATE STATS ONLY IF SUCCESS

    if ticket_id:
        update_stats(
            injected=1,
            source="chatbot"   # 👈 IMPORTANT
        )

    # =====================================================
    return jsonify({
        "reply": f"Ticket created successfully! Ticket ID: {ticket_id or 'Unknown ID'}"
    })

@app.route("/get_tickets", methods=["GET"])
def get_tickets():
    if "user" not in session:
        return jsonify({"tickets": []}), 401
    
    url = f"{SERVICENOW_INSTANCE}/api/now/table/{SERVICENOW_TABLE}?sysparm_limit=10&sysparm_order_by=sys_created_on&sysparm_order_direction=desc"
    headers = {"Accept": "application/json"}
    try:
        resp = requests.get(url, auth=(SERVICENOW_USER, SERVICENOW_PASS), headers=headers)
        if resp.status_code == 200:
            return jsonify({"tickets": resp.json().get("result", [])})
    except Exception as e:
        print(f"Error fetching tickets: {str(e)}")
        
    return jsonify({"tickets": []})

@app.route("/logout", methods=["POST"])
def logout():
    session.pop("user", None)
    return redirect("/")

@app.route("/process_mi", methods=["POST"])
def process_mi():
    try:
        result = mi_pred_agent.invoke({
            "action": "process"
        })

        if result.get("message"):
            return jsonify({
                "message": f"ℹ️ {result['message']}"
            })

        updated_count = result.get("updated_count", 0)

        if updated_count == 0:
            return jsonify({
                "message": "ℹ️ No open, unprocessed tickets available to evaluate."
            })

        mi_count = result.get("mi_count", 0)
        tickets = result.get("tickets", [])

        # GENERATE AI INSIGHTS
        generate_mi_insights(tickets)

        # UPDATED STATS (CLEAN WAY)

        update_stats(
            scanned=updated_count,
            mi_predicted=mi_count
        )
        # =====================================================

        return jsonify({
            "message": f"✅ Major Incident process completed. Updated {updated_count} tickets. ({mi_count} predicted as MI)",
            "scanned": updated_count,
            "mi_predicted": mi_count,
            "tickets": tickets 
        })

    except Exception as e:
        print("MI Processing Error:", str(e))
        return jsonify({
            "message": "❌ Error during Major Incident processing."
        }), 500
    
@app.route("/get_stats", methods=["GET"])
def get_stats():
    return load_stats()

@app.route("/inject_tickets", methods=["POST"])
def inject_tickets():
    try:
        file_path = "inject_data.csv"

        if not os.path.exists(file_path):
            return jsonify({
                "message": f"❌ File '{file_path}' not found. Please create it."
            })

        df = pd.read_csv(file_path)

        if 'description' not in df.columns:
            return jsonify({
                "message": "❌ CSV must contain a 'description' column."
            })

        success_count = 0

        url = f"{SERVICENOW_INSTANCE}/api/now/table/{SERVICENOW_TABLE}"
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json"
        }

        # =====================================================
        # LOOP THROUGH CSV
        # =====================================================
        for _, row in df.iterrows():
            desc = str(row['description'])

            payload = {
                "short_description": desc[:100],
                "description": desc,
                "u_aimi_processed": "no",
                "u_ai_ml_predict": "no",
                "caller_id": CALLER_ID
            }

            resp = requests.post(
                url,
                auth=(SERVICENOW_USER, SERVICENOW_PASS),
                headers=headers,
                json=payload
            )

            if resp.status_code in [200, 201]:
                success_count += 1

        # =====================================================
        # ✅ UPDATED STATS (CLEAN WAY)
        # =====================================================
        update_stats(
            injected=success_count,
            source="monitor"   # 👈 IMPORTANT
        )

        # =====================================================
        return jsonify({
            "message": f"✅ Successfully injected {success_count} tickets ",
            "count": success_count
        })

    except Exception as e:
        print("Injection Error:", str(e))
        return jsonify({
            "message": "❌ Error during ticket injection."
        }), 500

@app.route("/get_closed_count", methods=["GET"])
def get_closed_count():
    try:
        url = f"{SERVICENOW_INSTANCE}/api/now/table/{SERVICENOW_TABLE}"

        params = {
            "sysparm_query": "u_aimi_processed=yes^stateIN6,7^caller_id.name=Pavan kalyan",
            "sysparm_limit": 10000
        }

        resp = requests.get(
            url,
            auth=(SERVICENOW_USER, SERVICENOW_PASS),
            headers={"Accept": "application/json"},
            params=params
        )

        if resp.status_code != 200:
            return jsonify({"error": "Failed to fetch data"}), 500

        data = resp.json().get("result", [])

        closed_count = len(data)

        return jsonify({
            "closed_count": closed_count
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500
if __name__ == "__main__":
    app.run(debug=True)



@app.route("/get_insights", methods=["GET"])
def get_insights():

    try:
        with open("mi_insights.json", "r") as f:
            data = json.load(f)

        return jsonify(data)

    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 500