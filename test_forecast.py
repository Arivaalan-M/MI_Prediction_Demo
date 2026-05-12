#!/usr/bin/env python
"""
Quick test to verify forecast training module works
"""
import sys
import pandas as pd
from pathlib import Path

# Add project to path
project_path = Path(__file__).parent / "MI_Pred_usecase_project"
sys.path.insert(0, str(project_path))

print("Testing Forecast Training Module...")
print("="*60)

# Test 1: Check imports
try:
    from Train.train_forecast import ForecastTrainer, ForecastPredictor
    print("✅ Imports successful")
except Exception as e:
    print(f"❌ Import failed: {e}")
    sys.exit(1)

# Test 2: Load sample data
try:
    sample_file = Path(__file__).parent / "forecast_sample_data.csv"
    df = pd.read_csv(sample_file)
    print(f"✅ Sample data loaded: {len(df)} records")
    print(f"   Columns: {list(df.columns)}")
except Exception as e:
    print(f"❌ Failed to load sample data: {e}")
    sys.exit(1)

# Test 3: Train models
try:
    trainer = ForecastTrainer()
    results = trainer.train_all_models(df, date_col='created_date', target_col='ticket_id')
    print(f"✅ Training complete!")
    print(f"   Best model: {trainer.best_model_name}")
    print(f"   Models trained: {list(trainer.metrics.keys())}")
    
    # Save models
    trainer.save_models()
    print("✅ Models saved!")
    
except Exception as e:
    print(f"❌ Training failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n" + "="*60)
print("✅ ALL TESTS PASSED!")
print("="*60)
