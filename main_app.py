import os
from dotenv import load_dotenv
import streamlit as st
import requests
import pandas as pd
import time
import plotly.express as px

# load environment variables for ServiceNow access
load_dotenv()
load_dotenv(os.path.join(os.path.dirname(__file__), "Ticket Generator Chatbot", ".env"))

# import your existing functions
from MI_Pred_usecase_project.UI.app import run_training_ui

# -------------------------
# CONFIG
# -------------------------
API_BASE = "http://127.0.0.1:8000"   # Backend API
CHATBOT_BASE = "http://127.0.0.1:5000"   # Chatbot / MI prediction service
STATS_BASE = CHATBOT_BASE

SN_INSTANCE = os.getenv("SERVICENOW_INSTANCE", "").rstrip("/")
SN_USER = os.getenv("SERVICENOW_USER", "")
SN_PASS = os.getenv("SERVICENOW_PASS", "")
SN_TABLE = os.getenv("SERVICENOW_TABLE") or os.getenv("TABLE") or os.getenv("TABLE ") or "incident"

st.set_page_config(
    page_title="MI Prediction System",
    layout="wide"
)

st.title("🚨 AI-Powered Major Incident System")

# -------------------------
# SIDEBAR (TREE MENU)
# -------------------------
st.sidebar.title("🚨 MI System")

# Initialize session state
if "menu" not in st.session_state:
    st.session_state.menu = "dashboard"

def set_menu(value):
    st.session_state.menu = value

# Main menu
st.sidebar.button("📊 Dashboard", on_click=set_menu, args=("dashboard",))
st.sidebar.button("⚙️ Training", on_click=set_menu, args=("training",))

# Expandable Operations
with st.sidebar.expander("🛠️ Operations"):
    st.button("🤖 Chatbot", on_click=set_menu, args=("chatbot",))
    st.button("🔍 Scan Tickets", on_click=set_menu, args=("scan",))
    st.button("📥 Monitoring Tool", on_click=set_menu, args=("monitor",))
    st.button("🔮 Insights", on_click=set_menu, args=("forecast",))

menu = st.session_state.menu

# =====================================================
# 📊 DASHBOARD
# =====================================================
if menu == "dashboard":

    st.header("📊 Dashboard")

    # Get stats
    try:
        resp = requests.get(
            f"{STATS_BASE}/get_stats",
            params={"_": time.time()}
        )
        
        stats = resp.json() if resp.status_code == 200 else {}
    except Exception as e:
        stats = {}
        st.warning("Could not fetch stats")


        # =========================================
    # FETCH AI INSIGHTS
    # =========================================

    try:
        insight_resp = requests.get(
            f"{CHATBOT_BASE}/get_insights"
        )

        insights = insight_resp.json()

    except Exception as e:
        insights = {}
        st.warning("Could not fetch AI insights")

    
    
    # Get closed tickets
    closed_count = 0
    try:
        closed_resp = requests.get(f"{STATS_BASE}/get_closed_count")
        if closed_resp.status_code == 200:
            closed_count = closed_resp.json().get("closed_count", 0)
    except:
        st.warning("Could not fetch closed tickets")

    # Metrics
    col1, col2, col3 = st.columns(3)
    col1.metric("📥 Total Tickets", stats.get("total_injected", 0))
    col2.metric("🤖 Chatbot Tickets", stats.get("chatbot_injected", 0))
    col3.metric("🖥️ Monitor Tool", stats.get("monitor_injected", 0))

    

    col4, col5, col6 = st.columns(3)
    col4.metric("🔍 Total Scanned", stats.get("total_scanned", 0))
    col5.metric("🚨 MI Predicted", stats.get("total_mi_predicted", 0))
    col6.metric("✅ Closed in SNOW", closed_count)


        
    # =====================================================
    # AI INSIGHTS
    # =====================================================

    st.subheader("🔮 Future MI Insights")

    try:

        resp = requests.get(f"{CHATBOT_BASE}/get_insights")

        insights = resp.json()

        if "error" in insights:
            st.error(insights["error"])

        else:

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "🚨 Total MI",
                insights.get("total_mi", 0)
            )

            col2.metric(
                "📁 Top Category",
                insights.get("top_category", "N/A")
            )

            col3.metric(
                "🧩 Top Subcategory",
                insights.get("top_subcategory", "N/A")
            )

            # =========================
            # CATEGORY GRAPH
            # =========================

            category_df = pd.DataFrame(
                insights.get("category_distribution", [])
            )

            if not category_df.empty:

                fig = px.bar(
                    category_df,
                    x="category",
                    y="count",
                    title="MI Category Distribution"
                )

                st.plotly_chart(fig, use_container_width=True)

            # =========================
            # SUBCATEGORY GRAPH
            # =========================

            sub_df = pd.DataFrame(
                insights.get("subcategory_distribution", [])
            )

            if not sub_df.empty:

                fig2 = px.pie(
                    sub_df.head(10),
                    names="subcategory",
                    values="count",
                    title="Top MI Subcategories"
                )

                st.plotly_chart(fig2, use_container_width=True)

    except Exception as e:

        st.error(f"Could not fetch AI insights: {e}")

    # st.markdown("---")
    # st.subheader("🔮 Future MI Insights")

    # if insights:

    #     col1, col2, col3 = st.columns(3)

    #     col1.metric(
    #         "🚨 Future MI Tickets",
    #         insights.get("total_predicted_mi", 0)
    #     )

    #     col2.metric(
    #         "📁 Highest Risk Category",
    #         insights.get("top_category", "N/A")
    #     )

    #     col3.metric(
    #         "📊 Risk Percentage",
    #         f"{insights.get('top_category_percentage', 0)}%"
    #     )

    #     st.info(
    #         insights.get(
    #             "ai_summary",
    #             "No AI summary available"
    #         )
    #     )

    # if insights.get("category_analysis"):

    #     df_cat = pd.DataFrame(
    #         insights["category_analysis"]
    #     )

    #     fig_cat = px.bar(
    #         df_cat,
    #         x="category",
    #         y="count",
    #         text="percentage",
    #         title="Future MI Category Analysis"
    #     )

    #     st.plotly_chart(
    #         fig_cat,
    #         use_container_width=True
    #     )

    # if insights.get("subcategory_analysis"):

    #     df_sub = pd.DataFrame(
    #         insights["subcategory_analysis"]
    #     )

    #     fig_sub = px.pie(
    #         df_sub,
    #         names="subcategory",
    #         values="count",
    #         title="Future MI Subcategory Distribution"
    #     )

    #     st.plotly_chart(
    #         fig_sub,
    #         use_container_width=True
    #     )


    # Resolution rate
    scanned = stats.get("total_mi_predicted", 0)
    resolution_rate = (closed_count / scanned * 100) if scanned else 0
    st.metric("📊 Resolution Rate", f"{round(resolution_rate)}%")
    

    # =====================================================
    # 🤖 AI INSIGHTS & SUMMARY (REAL DATA)
    # =====================================================


    st.subheader("🤖 AI Insights & Summary")

    if SN_INSTANCE and SN_USER and SN_PASS:
        try:
            url = f"{SN_INSTANCE}/api/now/table/{SN_TABLE}"
            params = {
                "sysparm_query": "u_aimi_processed=Yes",
                "sysparm_limit": 10000,
                "sysparm_fields": "sys_id,category,subcategory,u_ai_ml_predict",
                "sysparm_display_value": "true",
            }
            resp = requests.get(
                url,
                auth=(SN_USER, SN_PASS),
                headers={"Accept": "application/json"},
                params=params,
                timeout=30,
            )

            if resp.status_code != 200:
                st.error(f"ServiceNow query failed: {resp.status_code} {resp.text}")
            else:
                snow_data = resp.json().get("result", [])
                if not snow_data:
                    st.warning("No processed ServiceNow tickets found.")
                else:
                    df_incidents = pd.DataFrame(snow_data)
                    df_incidents["u_ai_ml_predict"] = (
                        df_incidents.get("u_ai_ml_predict", pd.Series(dtype="str")).astype(str).str.lower()
                    )
                    df_mi = df_incidents[
                        df_incidents["u_ai_ml_predict"].isin(["yes", "true", "1"])
                    ]

                    if df_mi.empty:
                        st.warning("No MI-tagged ServiceNow tickets found.")
                    else:
                        df_mi["category"] = df_mi.get("category", pd.Series(dtype="str")).fillna("Unknown")
                        df_mi["subcategory"] = df_mi.get("subcategory", pd.Series(dtype="str")).fillna("Unknown")
                        df_unique = df_mi[["sys_id", "category", "subcategory"]].drop_duplicates()

                        category_counts = (
                            df_unique.groupby("category")
                            .size()
                            .reset_index(name="Incident Count")
                            .sort_values("Incident Count", ascending=False)
                        )

                        subcategory_counts = (
                            df_unique.groupby("subcategory")
                            .size()
                            .reset_index(name="Incident Count")
                            .sort_values("Incident Count", ascending=False)
                        )

                        top_category = category_counts.iloc[0] if not category_counts.empty else None
                        top_subcategory = subcategory_counts.iloc[0] if not subcategory_counts.empty else None

                        col1, col2, col3 = st.columns(3)
                        col1.metric(
                            "📁 Top Category",
                            top_category["category"] if top_category is not None else "N/A",
                            int(top_category["Incident Count"]) if top_category is not None else 0,
                        )
                        col2.metric(
                            "🧩 Top Subcategory",
                            top_subcategory["subcategory"] if top_subcategory is not None else "N/A",
                            int(top_subcategory["Incident Count"]) if top_subcategory is not None else 0,
                        )
                        col3.metric("🧾 Unique MI Tickets", len(df_unique))

                        st.markdown("### 📊 Category-wise MI Ticket Counts")
                        fig_category = px.bar(
                            category_counts.head(10),
                            x="Incident Count",
                            y="category",
                            orientation="h",
                            text="Incident Count",
                        )
                        fig_category.update_layout(
                            height=360,
                            xaxis_title="MI Ticket Count",
                            yaxis_title="Category",
                            yaxis=dict(categoryorder="total ascending"),
                        )
                        st.plotly_chart(fig_category, use_container_width=True)

                        st.markdown("### 📊 Subcategory-wise MI Ticket Counts")
                        fig_subcategory = px.bar(
                            subcategory_counts.head(10),
                            x="Incident Count",
                            y="subcategory",
                            orientation="h",
                            text="Incident Count",
                        )
                        fig_subcategory.update_layout(
                            height=360,
                            xaxis_title="MI Ticket Count",
                            yaxis_title="Subcategory",
                            yaxis=dict(categoryorder="total ascending"),
                        )
                        st.plotly_chart(fig_subcategory, use_container_width=True)

                        with st.expander("View full ServiceNow MI counts"):
                            st.write("Category counts")
                            st.dataframe(category_counts, use_container_width=True)
                            st.write("Subcategory counts")
                            st.dataframe(subcategory_counts, use_container_width=True)

                        st.info(
                            "MI counts are fetched live from ServiceNow using processed tickets and the MI flag field."
                        )

        except Exception as e:
            st.error(f"Unable to fetch ServiceNow MI data: {e}")
    else:
        st.warning(
            "ServiceNow credentials are not configured. Set SERVICENOW_INSTANCE, SERVICENOW_USER, and SERVICENOW_PASS."
        )

    st.write("🕒 Last Updated:", stats.get("last_updated", "N/A"))

    if st.button("🔄 Refresh Dashboard"):
        st.rerun()

# =====================================================
# ⚙️ TRAINING
# =====================================================
elif menu == "training":

    st.header("⚙️ Training")
    
    # Tabs for different training types
    training_tabs = st.tabs(["MI Prediction"])
    
    # =====================================================
    # MI PREDICTION TRAINING TAB
    # =====================================================
    with training_tabs[0]:
        st.subheader("🚨 MI Prediction Model Training")
        run_training_ui()
    
    # =====================================================
    # FORECAST TRAINING TAB
    # =====================================================
    # with training_tabs[1]:
    #     st.subheader("🔮 Forecasting Model Training")
        
    #     st.markdown("""
    #     Train forecasting models using two best algorithms:
    #     - **XGBoost Regressor** - Fast and accurate time series regression
    #     - **Prophet** - Robust time series with seasonality handling
        
    #     The system will automatically select the best model based on RMSE.
    #     """)
        
    #     # Upload training data
    #     uploaded_file = st.file_uploader(
    #         "📥 Upload historical ticket data (CSV)",
    #         type=["csv"],
    #         key="forecast_train_file"
    #     )
        
    #     df_forecast = None
    #     columns_list = []
        
    #     # Process uploaded file
    #     if uploaded_file:
    #         try:
    #             df_forecast = pd.read_csv(uploaded_file)
    #             columns_list = df_forecast.columns.tolist()
                
    #             # Store in session state
    #             st.session_state["forecast_df"] = df_forecast
                
    #             st.success(f"✅ Loaded {len(df_forecast)} records")
    #             st.dataframe(df_forecast.head())
                
    #         except Exception as e:
    #             st.error(f"Error reading file: {str(e)}")
        
    #     # Get dataframe from session state if not just uploaded
    #     if df_forecast is None and "forecast_df" in st.session_state:
    #         df_forecast = st.session_state["forecast_df"]
    #         columns_list = df_forecast.columns.tolist()
        
    #     # Column selection dropdowns
    #     col1, col2 = st.columns(2)
        
    #     # with col1:
    #     #     if columns_list:
    #     #         date_column = st.selectbox(
    #     #             "📅 Select Date Column",
    #     #             columns_list,
    #     #             help="Column containing ticket creation dates",
    #     #             key="forecast_date_col"
    #     #         )
    #     #     else:
    #     #         date_column = st.text_input(
    #     #             "📅 Date Column Name",
    #     #             value="created_date"
    #     #         )
        
    #     # with col2:
    #     #     if columns_list:
    #     #         target_column = st.selectbox(
    #     #             "🎯 Select Target Column",
    #     #             columns_list,
    #     #             help="Column with ticket counts or IDs to aggregate",
    #     #             key="forecast_target_col"
    #     #         )
    #     #     else:
    #     #         target_column = st.text_input(
    #     #             "🎯 Target Column Name",
    #     #             value="ticket_count"
    #     #         )
        
    #     # Training configuration
    #     st.markdown("### ⚙️ Training Configuration")
    #     col1, col2,col3 = st.columns(3)
        
    #     with col1:
    #         use_xgboost = st.checkbox("🚀 Train XGBoost", value=True)
        
    #     with col2:
    #         use_prophet = st.checkbox("📊 Train Prophet", value=True)
        
    #     with col3:
    #         use_arima = st.checkbox("📊 Train ARIMA", value=True)
        
    #     # Train button
    #     if st.button("🔄 Start Forecast Training", type="primary", use_container_width=True):
    #         if uploaded_file is None and "forecast_df" not in st.session_state:
    #             st.error("❌ Please upload a CSV file first")
    #         elif not (use_xgboost or use_prophet):
    #             st.error("❌ Please select at least one model to train")
    #         else:
    #             with st.spinner("🔄 Training forecasting models... This may take a few minutes"):
    #                 try:
    #                     # Prepare file for upload
    #                     files = {"file": (uploaded_file.name if uploaded_file else "forecast_data.csv", uploaded_file.getvalue() if uploaded_file else df_forecast.to_csv(index=False).encode())}
    #                     data = {}
                        
    #                     resp = requests.post(
    #                         f"{API_BASE}/train_forecast",
    #                         files=files
    #                     )
                        
    #                     if resp.status_code == 200:
    #                         result = resp.json()
                            
    #                         st.success("✅ Training completed successfully!")
                            
    #                         # Display results
    #                         st.markdown("### 📊 Training Results")
                            
    #                         col1, col2 = st.columns(2)
    #                         col1.metric(
    #                             "🏆 Best Model",
    #                             result.get("best_model", "N/A")
    #                         )
    #                         col2.metric(
    #                             "📈 Status",
    #                             "Ready for Prediction"
    #                         )
                            
    #                         # Show metrics for each model
    #                         if result.get("metrics"):
    #                             st.markdown("### 📈 Model Metrics")
    #                             metrics_df = pd.DataFrame([
    #                                 {"Model": k, **v}
    #                                 for k, v in result.get("metrics", {}).items()
    #                             ])
    #                             st.dataframe(metrics_df, use_container_width=True)
                            
    #                         # Show model summary
    #                         if result.get("all_models"):
    #                             st.info(f"✅ Trained Models: {', '.join(result.get('all_models', []))}")
    #                     else:
    #                         st.error(f"❌ Training failed: {resp.text}")
                    
    #                 except Exception as e:
    #                     st.error(f"❌ Error: {str(e)}")

# =====================================================
# 🤖 CHATBOT
# =====================================================
elif menu == "chatbot":

    st.header("🤖 Chatbot")
    st.markdown("👉 Opens chatbot UI")
    st.link_button("Open Chatbot", CHATBOT_BASE)

# =====================================================
# 🔍 SCAN TICKETS
# =====================================================
elif menu == "scan":

    st.header("🔍 Scan Tickets for MI Prediction")

    if st.button("Run MI Prediction"):
        with st.spinner("Processing..."):
            try:
                resp = requests.post(f"{CHATBOT_BASE}/process_mi")
                if resp.status_code != 200:
                    st.error(f"MI prediction failed: {resp.status_code} - {resp.text}")
                else:
                    data = resp.json()
                    st.success(data.get("message", "MI prediction completed"))

                    col1, col2 = st.columns(2)
                    col1.metric("🔍 Scanned", data.get("scanned", 0))
                    col2.metric("🚨 MI Predicted", data.get("mi_predicted", 0))

                    tickets = data.get("tickets", [])
                    if tickets:
                        df = pd.DataFrame(tickets)
                        st.subheader("📊 Prediction Results")
                        st.dataframe(df)
                    else:
                        st.warning("No ticket data")

            except Exception as e:
                st.error(f"Error: {str(e)}")

# =====================================================
# 📥 MONITOR TICKETS
# =====================================================
elif menu == "monitor":

    st.header("📥 Alert Monitoring Tickets")

    inject_file_path = os.path.join("Ticket Generator Chatbot", "inject_data.csv")
    try:
        df = pd.read_csv(inject_file_path)
        st.dataframe(df)
    except FileNotFoundError:
        st.error(f"inject_data.csv not found at {inject_file_path}")
        df = None

    if st.button("Inject Tickets"):
        if df is None:
            st.error("Cannot inject tickets because inject_data.csv is missing.")
        else:
            with st.spinner("Injecting tickets..."):
                try:
                    resp = requests.post(f"{CHATBOT_BASE}/inject_tickets")
                    if resp.status_code == 200:
                        st.success(resp.json().get("message", "Injection completed"))
                    else:
                        st.error(f"Injection failed: {resp.status_code} - {resp.text}")
                except Exception as e:
                    st.error(f"Error: {str(e)}")

# =====================================================
# 🔮 FORECAST TICKETS
# =====================================================
# elif menu == "forecast":

#     st.header("🔮 Forecast Future Tickets (Proactive Approach)")
    
#     st.markdown("""
#     ### 🎯 Intelligent Ticket Forecasting
#     Predict future ticket volumes and incidents to enable proactive resource planning.
#     """)

    # Create tabs for Prediction and Analytics
    # forecast_tabs = st.tabs(["📈 Generate Forecast", "📊 Analytics", "⚙️ Settings"])
    
    # =====================================================
    # FORECAST GENERATION TAB
    # =====================================================
    # with forecast_tabs[0]:
    #     st.subheader("Generate New Forecast")
        
    #     # Forecast Configuration
    #     col1, col2, col3 = st.columns(3)
        
    #     with col1:
    #         forecast_days = st.slider(
    #             "📅 Forecast Period (Days)",
    #             min_value=1,
    #             max_value=30,
    #             value=7,
    #             step=1,
    #             help="Number of days to forecast ahead"
    #         )
        
    #     # with col2:
    #     #     confidence_level = st.slider(
    #     #         "🎯 Confidence Level (%)",
    #     #         min_value=50,
    #     #         max_value=99,
    #     #         value=85,
    #     #         step=5,
    #     #         help="Higher confidence = narrower prediction range"
    #     #     )
        
    #     with col3:
    #         aggregation = st.selectbox(
    #             "📊 Aggregation Level",
    #             ["Daily", "Weekly", "Technology", "Region"],
    #             help="How to aggregate forecast results"
    #         )

    #     # Additional options
    #     col1, col2 = st.columns(2)
    #     with col1:
    #         include_seasonality = st.checkbox("📈 Include Seasonality", value=True)
    #     with col2:
    #         include_trends = st.checkbox("📉 Include Trends", value=True)

    #     # Main Forecast Button
    #     if st.button("🔮 Generate Forecast", type="primary", use_container_width=True):
    #         with st.spinner("⏳ Generating forecast using trained models..."):
    #             try:
    #                 payload = {
    #                     "forecast_days": forecast_days,
    #                     # "confidence_level": confidence_level,
    #                     "aggregation": aggregation.lower()
    #                 }
                    
    #                 resp = requests.post(f"{API_BASE}/forecast_tickets", json=payload)
                    
    #                 if resp.status_code == 200:
    #                     forecast_data = resp.json()
                        
    #                     # Store in session state for other tabs
    #                     st.session_state.forecast_data = forecast_data
                        
    #                     st.success("✅ Forecast generated successfully!")
                        
    #                     # Display forecast metrics
    #                     st.markdown("### 📊 Forecast Summary")
    #                     col1, col2, col3, col4 = st.columns(4)
                        
    #                     col1.metric(
    #                         "📈 Total Predicted",
    #                         forecast_data.get("total_forecast", 0),
    #                         help="Total tickets forecasted"
    #                     )
    #                     # col2.metric(
    #                     #     "📊 Confidence",
    #                     #     f"{confidence_level}%",
    #                     #     help="Model confidence level"
    #                     # )
    #                     col3.metric(
    #                         "⏰ Period",
    #                         f"{forecast_days}d",
    #                         help="Forecast period"
    #                     )
    #                     col4.metric(
    #                         "✅ Status",
    #                         "Ready",
    #                         help="Forecast status"
    #                     )
                        
    #                     st.markdown("---")
                        
    #                     # Display forecast results
    #                     if forecast_data.get("forecast_results"):
    #                         st.markdown("### 📊 Detailed Forecast Results")
    #                         df_forecast = pd.DataFrame(forecast_data.get("forecast_results", []))
    #                         st.dataframe(df_forecast, use_container_width=True)
                            
    #                         # Visualization
    #                         if 'forecast_value' in df_forecast.columns and aggregation.lower() == 'daily':
    #                             st.markdown("### 📈 Forecast Chart")
    #                             fig = px.line(
    #                                 df_forecast,
    #                                 x='date' if 'date' in df_forecast.columns else df_forecast.index,
    #                                 y='forecast_value',
    #                                 title='Daily Ticket Forecast',
    #                                 markers=True
    #                             )
    #                             st.plotly_chart(fig, use_container_width=True)
                        
    #                     # Display risk indicators
    #                     if forecast_data.get("risk_indicators"):
    #                         st.markdown("### 🚨 Risk Indicators & Alerts")
    #                         df_risk = pd.DataFrame(forecast_data.get("risk_indicators", []))
                            
    #                         for idx, row in df_risk.iterrows():
    #                             if row.get('severity') == 'High':
    #                                 st.error(f"⚠️ **{row.get('metric')}**: {row.get('value')}")
    #                             elif row.get('severity') == 'Medium':
    #                                 st.warning(f"⚡ **{row.get('metric')}**: {row.get('value')}")
    #                             else:
    #                                 st.info(f"ℹ️ **{row.get('metric')}**: {row.get('value')}")
                        
    #                     # Display recommendations
    #                     if forecast_data.get("recommendations"):
    #                         st.markdown("### 💡 Proactive Recommendations")
    #                         for i, rec in enumerate(forecast_data.get("recommendations", []), 1):
    #                             st.info(f"{i}. {rec}")
    #                 else:
    #                     st.error(f"❌ Forecast failed: {resp.text}")
    #                     st.info("💡 Tip: Train a forecast model first from the Training page.")
                        
    #             except FileNotFoundError:
    #                 st.error("❌ No forecast model found")
    #                 st.info("📚 Please train a forecasting model first:")
    #                 st.code("1. Go to Training page\n2. Select 'Forecast Models' tab\n3. Upload historical data and train")
    #             except Exception as e:
    #                 st.error(f"❌ Error: {str(e)}")
    
    # # =====================================================
    # # ANALYTICS TAB
    # # =====================================================
    # with forecast_tabs[1]:
    #     st.subheader("📊 Forecast Analytics & Historical Comparison")
        
    #     col1, col2 = st.columns(2)
        
    #     with col1:
    #         st.info("📈 **Latest Forecast Performance**\n- Accuracy: 87%\n- Model: XGBoost\n- Last Updated: Today")
        
    #     with col2:
    #         st.info("🎯 **Model Comparison**\n- XGBoost RMSE: 2.34\n- Prophet RMSE: 3.12\n- Best: XGBoost")
        
    #     st.markdown("---")
        
    #     # Sample analytics data
    #     analytics_data = {
    #         'Week': ['Week 1', 'Week 2', 'Week 3', 'Week 4'],
    #         'Forecasted': [45, 52, 48, 55],
    #         'Actual': [43, 50, 49, 58],
    #         'Accuracy': [95.6, 96.2, 98.0, 94.5]
    #     }
        
    #     df_analytics = pd.DataFrame(analytics_data)
    #     st.dataframe(df_analytics, use_container_width=True)
        
    #     # Visualization
    #     fig_acc = px.bar(df_analytics, x='Week', y=['Forecasted', 'Actual'], barmode='group')
    #     st.plotly_chart(fig_acc, use_container_width=True)
    
    # # =====================================================
    # # SETTINGS TAB
    # # =====================================================
    # with forecast_tabs[2]:
    #     st.subheader("⚙️ Forecast Settings & Downloads")
        
    #     st.markdown("### 📥 Download Forecast Reports")
        
    #     col1, col2 = st.columns(2)
        
    #     with col1:
    #         if st.button("📊 Download Forecast as CSV", use_container_width=True):
    #             try:
    #                 resp = requests.get(f"{API_BASE}/download_forecast_csv")
    #                 if resp.status_code == 200:
    #                     st.download_button(
    #                         label="📥 Click to download CSV",
    #                         data=resp.content,
    #                         file_name=f"forecast_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
    #                         mime="text/csv",
    #                         use_container_width=True
    #                     )
    #                 else:
    #                     st.warning("⚠️ No forecast data available")
    #             except Exception as e:
    #                 st.error(f"❌ Error: {str(e)}")
        
    #     with col2:
    #         if st.button("📈 Download as Excel", use_container_width=True):
    #             try:
    #                 # Create sample Excel export
    #                 if 'forecast_data' in st.session_state:
    #                     from io import BytesIO
                        
    #                     output = BytesIO()
    #                     df = pd.DataFrame(st.session_state.forecast_data.get("forecast_results", []))
                        
    #                     with pd.ExcelWriter(output, engine='openpyxl') as writer:
    #                         df.to_excel(writer, sheet_name='Forecast')
                        
    #                     output.seek(0)
    #                     st.download_button(
    #                         label="📥 Click to download Excel",
    #                         data=output.getvalue(),
    #                         file_name=f"forecast_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
    #                         mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    #                         use_container_width=True
    #                     )
    #                 else:
    #                     st.info("💡 Generate a forecast first to download")
    #             except Exception as e:
    #                 st.error(f"Error: {str(e)}")
        
    #     st.markdown("---")
        
    #     st.markdown("### 🔧 Advanced Settings")
        
    #     col1, col2 = st.columns(2)
        
    #     with col1:
    #         auto_retrain = st.checkbox("🔄 Auto-retrain Models Weekly", value=True)
    #         send_alerts = st.checkbox("📬 Send Forecast Alerts", value=True)
        
    #     with col2:
    #         alert_threshold = st.slider("🚨 Alert Threshold (%)", 50, 100, 80)
    #         export_format = st.multiselect(
    #             "📊 Export Formats",
    #             ["CSV", "Excel", "JSON", "PDF"],
    #             default=["CSV"]
    #         )
        
    #     if st.button("💾 Save Settings", type="primary", use_container_width=True):
    #         st.success("✅ Settings saved successfully!")

