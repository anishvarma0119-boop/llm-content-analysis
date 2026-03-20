import json
import os
import sys
from typing import Dict, List, Any

# Add the current directory to sys.path to allow imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data.breast_cancer_dataset import get_ground_truth_ne, get_ground_truth_np
from src.evaluation import EvaluationManager

def load_json(filepath: str) -> Dict:
    if not os.path.exists(filepath):
        print(f"Error: File not found: {filepath}")
        return {}
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)

def main():
    # Define paths
    base_dir = os.path.dirname(os.path.abspath(__file__))
    # Adjust this path based on your actual directory structure
    # Based on analysis: Root/.checkpoints and Root/Automating.../411project
    checkpoints_dir = os.path.abspath(os.path.join(base_dir, "../../.checkpoints"))
    
    print(f"Looking for checkpoints in: {checkpoints_dir}")
    
    if not os.path.exists(checkpoints_dir):
        print("Checkpoints directory not found!")
        # Try alternative path just in case
        checkpoints_dir = os.path.abspath(os.path.join(base_dir, "../.checkpoints"))
        print(f"Trying alternative: {checkpoints_dir}")
        if not os.path.exists(checkpoints_dir):
             print("Checkpoints directory still not found. Exiting.")
             return

    # Prepare Ground Truth - Moved inside loop
    # ground_truth_ne = {post['id']: post['ground_truth_ne'] for post in BREAST_CANCER_POSTS}
    # ground_truth_np = {post['id']: post['ground_truth_np'] for post in BREAST_CANCER_POSTS}

    eval_manager = EvaluationManager()
    
    rounds = [1, 2, 3]
    results = []

    print("\n" + "="*50)
    print("FINAL REPORT GENERATION")
    print("="*50 + "\n")

    for round_num in rounds:
        annotation_file = os.path.join(checkpoints_dir, f"round_{round_num}_annotations.json")
        annotation_data = load_json(annotation_file)
        
        if not annotation_data or "annotations" not in annotation_data:
            print(f"Skipping Round {round_num} (No data or invalid format)")
            continue
            
        annotations = annotation_data["annotations"]

        # Get Ground Truth for this round
        try:
            ground_truth_ne = get_ground_truth_ne(round_num)
            ground_truth_np = get_ground_truth_np(round_num)
        except ValueError as e:
            print(f"Error getting ground truth for round {round_num}: {e}")
            continue

        # Calculate Metrics
        ne_agreement = eval_manager.calculate_ne_agreement(annotations)
        np_agreement = eval_manager.calculate_np_agreement(annotations)
        ne_accuracy = eval_manager.calculate_ne_accuracy(annotations, ground_truth_ne)
        np_accuracy = eval_manager.calculate_np_accuracy(annotations, ground_truth_np)
        
        results.append({
            "Round": round_num,
            "NE Agreement": ne_agreement,
            "NP Agreement": np_agreement,
            "NE Accuracy": ne_accuracy,
            "NP Accuracy": np_accuracy
        })

    # Print Table
    print(f"{'Round':<10} | {'NE Agreement':<15} | {'NP Agreement':<15} | {'NE Accuracy':<15} | {'NP Accuracy':<15}")
    print("-" * 80)
    
    for res in results:
        print(f"{res['Round']:<10} | {res['NE Agreement']:<15.2%} | {res['NP Agreement']:<15.2%} | {res['NE Accuracy']:<15.2%} | {res['NP Accuracy']:<15.2%}")

    print("\n" + "="*50)
    print("End of Report")
    print("="*50)

if __name__ == "__main__":
    main()
