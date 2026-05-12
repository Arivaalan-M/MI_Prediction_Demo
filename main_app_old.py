import streamlit as st
import os
import requests
import pandas as pd
import time
from MI_Pred_usecase_project.UI.app import run_training_ui

FASTAPI_URL = "http://127.0.0.1:8000"
FLASK_URL = "http://127.0.0.1:5000"

st.set_page_config(page_title="MI System", layout="wide")


# Sidebar menu
menu = st.sidebar.radio(
    "Menu",
    ["Dashboard", "Training", "Chatbot", "Scan Tickets", "Monitor Tickets"]
)

# ================= DASHBOARD =================
if menu == "Dashboard":
    st.title("📊 Dashboard")
    try:
        # -----------------------------
        # 🔹 GET INTERNAL STATS
        # -----------------------------
        resp = requests.get(
            "http://127.0.0.1:5000/get_stats",
            params={"_": time.time()}
        )

        stats = {}
        if resp.status_code == 200:
            stats = resp.json()
        else:
            st.error(f"Stats API Error: {resp.status_code}")

        # -----------------------------
        # 🔹 GET CLOSED TICKETS FROM SNOW
        # -----------------------------
        closed_count = 0
        try:
            closed_resp = requests.get(
                "http://127.0.0.1:5000/get_closed_count"
            )
            if closed_resp.status_code == 200:
                closed_count = closed_resp.json().get("closed_count", 0)
        except Exception as e:
            st.warning("Could not fetch closed tickets")

        # -----------------------------
        # 🔹 FIRST ROW
        # -----------------------------
        col1, col2, col3 = st.columns(3)

        col1.metric("📥 Total Tickets", stats.get("total_injected", 0))
        col2.metric("🤖 Chatbot Tickets", stats.get("chatbot_injected", 0))
        col3.metric("🖥️ Monitor Tickets", stats.get("monitor_injected", 0))

        # -----------------------------
        # 🔹 SECOND ROW
        # -----------------------------
        col4, col5, col6 = st.columns(3)

        col4.metric("🔍 Total Scanned", stats.get("total_scanned", 0))
        col5.metric("🚨 MI Predicted", stats.get("total_mi_predicted", 0))
        col6.metric("✅ Closed in SNOW", closed_count)   # 👈 NEW

        # -----------------------------
        # 🔹 RESOLUTION RATE
        # -----------------------------
        scanned = stats.get("total_scanned", 0)

        resolution_rate = (
            (closed_count / scanned) * 100
            if scanned else 0
        )

        st.metric("📊 Resolution Rate", f"{resolution_rate:.2f}%")

        # -----------------------------
        # 🔹 LAST UPDATED
        # -----------------------------
        st.write("🕒 Last Updated:", stats.get("last_updated", "N/A"))

        # -----------------------------
        # 🔹 REFRESH BUTTON
        # -----------------------------
        if st.button("🔄 Refresh Dashboard"):
            st.rerun()

    except Exception as e:
        st.error(f"Connection Error: {str(e)}")

# ================= TRAINING =================
elif menu == "Training":
    run_training_ui()

# ================= CHATBOT =================
elif menu == "Chatbot":
    st.title("🤖 Chatbot")

    st.write("Click below to open chatbot UI")

    chatbot_url = "http://127.0.0.1:5000"

    st.link_button("🚀 Open Chatbot", chatbot_url)

    st.info("Chatbot will open in a new browser tab")
elif menu == "Scan Tickets":
    st.title("🔍 Scan Tickets for MI Prediction")

    st.write("This will analyze open tickets and predict Major Incidents.")

    if st.button("Run MI Prediction"):
        with st.spinner("Processing tickets..."):
            resp = requests.post("http://127.0.0.1:5000/process_mi")

        if resp.status_code == 200:
            data = resp.json()

            st.success(data["message"])

            # Metrics
            col1, col2 = st.columns(2)
            col1.metric("🔍 Scanned", data.get("scanned", 0))
            col2.metric("🚨 MI Predicted", data.get("mi_predicted", 0))

            # Table
            tickets = data.get("tickets", [])

            if tickets:
                df = pd.DataFrame(tickets)

                st.subheader("📊 Prediction Results")
                st.dataframe(df)
elif menu == "Monitor Tickets":
    st.title("📥 Monitor Tickets")
    file_path = "Ticket Generator Chatbot\inject_data.csv"

    # -------- CSV PREVIEW --------
    if os.path.exists(file_path):
        df = pd.read_csv(file_path)
        # st.subheader(" Preview")
        st.dataframe(df.head(100))
    else:
        st.warning("CSV file not found")

    # -------- INJECT BUTTON --------
    if st.button("📤 Inject Tickets"):
        with st.spinner("Injecting tickets..."):
            try:
                resp = requests.post("http://127.0.0.1:5000/inject_tickets")

                if resp.status_code == 200:
                    data = resp.json()
                    st.success(data.get("message"))
                else:
                    st.error(resp.text)

            except Exception as e:
                st.error(f"Error: {str(e)}")