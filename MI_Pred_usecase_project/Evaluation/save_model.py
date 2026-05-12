import os
import json
import joblib

def pick_and_save(eval_json, out_json):
    with open(eval_json, "r") as f:
        eval_results = json.load(f)

    # Pick best model based on test_accuracy
    best_model_name = max(eval_results, key=lambda m: eval_results[m]["test_accuracy"])
    best_model_file = eval_results[best_model_name]["model_file"]

    if not best_model_file or not os.path.exists(best_model_file):
        raise FileNotFoundError(f"Model file for {best_model_name} not found: {best_model_file}")

    best_model = joblib.load(best_model_file)

    # Save best model summary
    best_summary = {
        "model_name": best_model_name,
        "test_accuracy": eval_results[best_model_name]["test_accuracy"],
        "best_params": eval_results[best_model_name].get("best_params", {}),
        "model_file": best_model_file
    }

    with open(out_json, "w") as f:
        json.dump(best_summary, f, indent=4)

    print(f"✅ Best model ({best_model_name}) saved in {out_json}")
    return best_model, best_summary
