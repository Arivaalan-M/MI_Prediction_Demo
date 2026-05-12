import subprocess
import sys
import os
import time

processes = []

base_dir = os.getcwd()

try:
    print("🚀 Starting all services...\n")

    # Paths
    run_path = os.path.join(base_dir, "MI_Pred_usecase_project", "run.py")
    flask_path = os.path.join(base_dir, "Ticket Generator Chatbot", "app.py")
    streamlit_path = os.path.join(base_dir, "UI", "app.py")

    # 1️⃣ FastAPI
    p1 = subprocess.Popen([sys.executable, run_path])
    processes.append(p1)
    print("✅ FastAPI started")

    time.sleep(2)

    # 2️⃣ Flask
    p2 = subprocess.Popen([sys.executable, flask_path])
    processes.append(p2)
    print("✅ Flask started")

    time.sleep(2)

    # 3️⃣ Streamlit
    p3 = subprocess.Popen([
        "streamlit", "run", streamlit_path,
        "--server.port", "8501"
    ])
    processes.append(p3)
    print("✅ Streamlit started")

    print("\n🎯 All services running...")

    for p in processes:
        p.wait()

except KeyboardInterrupt:
    print("\n🛑 Stopping all services...")
    for p in processes:
        p.terminate()