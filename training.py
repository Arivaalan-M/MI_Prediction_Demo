import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

# ==========================================
# CONFIG
# ==========================================

NUM_ROWS = 5000

START_DATE = datetime(2022, 1, 1)
END_DATE = datetime(2025, 12, 31)

# ==========================================
# MASTER DATA
# ==========================================

categories = [
    "Network",
    "Database",
    "Cloud",
    "SAP",
    "Application",
    "Security",
    "Storage",
    "Middleware",
    "AWS",
    "Azure"
]

priorities = ["P1", "P2"]

regions = [
    "APAC",
    "US",
    "Europe",
    "Middle East"
]

assignment_groups = [
    "Network Team",
    "CloudOps",
    "DBA Team",
    "Security Operations",
    "SAP Support",
    "Application Support",
    "Infrastructure Team"
]

root_causes = [
    "Server Down",
    "Memory Leak",
    "Database Failure",
    "Network Congestion",
    "Patch Failure",
    "Configuration Drift",
    "Security Breach",
    "Storage Full",
    "CPU Spike",
    "Application Crash"
]

states = [
    "Resolved",
    "Closed",
    "In Progress"
]

business_services = [
    "SAP S4",
    "Salesforce",
    "Oracle ERP",
    "Azure Infra",
    "AWS Production",
    "VPN Gateway",
    "Email Service",
    "Payment Gateway"
]

# ==========================================
# RANDOM DATE GENERATOR
# ==========================================

def random_date(start, end):

    delta = end - start

    random_days = random.randint(0, delta.days)

    random_seconds = random.randint(0, 86400)

    return start + timedelta(
        days=random_days,
        seconds=random_seconds
    )

# ==========================================
# SYNTHETIC DATA GENERATION
# ==========================================

data = []

for i in range(NUM_ROWS):

    opened_at = random_date(
        START_DATE,
        END_DATE
    )

    outage_hours = random.randint(1, 24)

    resolved_at = opened_at + timedelta(
        hours=outage_hours
    )

    priority = np.random.choice(
        priorities,
        p=[0.7, 0.3]
    )

    category = random.choice(categories)

    assignment_group = random.choice(
        assignment_groups
    )

    region = random.choice(regions)

    root_cause = random.choice(root_causes)

    business_service = random.choice(
        business_services
    )

    affected_users = random.randint(100, 10000)

    outage_duration = random.randint(10, 1440)

    ticket_volume = random.randint(1, 25)

    sla_breach = np.random.choice(
        ["Yes", "No"],
        p=[0.35, 0.65]
    )

    reopen_count = random.randint(0, 5)

    change_related = np.random.choice(
        ["Yes", "No"],
        p=[0.4, 0.6]
    )

    risk_score = random.randint(60, 100)

    row = {

        "ticket_id": f"MI{i+1:05d}",

        "opened_at": opened_at,

        "resolved_at": resolved_at,

        "priority": priority,

        "category": category,

        "region": region,

        "assignment_group": assignment_group,

        "business_service": business_service,

        "root_cause": root_cause,

        "state": random.choice(states),

        "major_incident": "Yes",

        "affected_users": affected_users,

        "outage_duration_minutes": outage_duration,

        "ticket_volume": ticket_volume,

        "sla_breach": sla_breach,

        "reopen_count": reopen_count,

        "change_related": change_related,

        "risk_score": risk_score
    }

    data.append(row)

# ==========================================
# CREATE DATAFRAME
# ==========================================

df = pd.DataFrame(data)

# ==========================================
# SORT BY DATE
# ==========================================

df = df.sort_values("opened_at")

# ==========================================
# SAVE CSV
# ==========================================

csv_name = "synthetic_mi_dataset_5000_rows.csv"

df.to_csv(csv_name, index=False)

# ==========================================
# OUTPUT
# ==========================================

print(df.head())

print("\nDataset Shape:", df.shape)

print("\nDate Range:")
print(df["opened_at"].min())
print(df["opened_at"].max())

print(f"\nCSV Saved: {csv_name}")