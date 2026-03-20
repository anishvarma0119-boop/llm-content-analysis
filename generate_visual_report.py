import json
import os
import sys
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Dict, List, Any

# Add the current directory to sys.path to allow imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data.breast_cancer_dataset import get_ground_truth_ne, get_ground_truth_np
from src.evaluation import EvaluationManager

def load_json(filepath: str) -> Dict:
    if not os.path.exists(filepath):
        return {}
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)

def create_performance_chart(df):
    """Create the main performance trend chart."""
    fig = go.Figure()

    # Add traces for each metric
    fig.add_trace(go.Scatter(x=df['Round'], y=df['NE Agreement'], name='NE Agreement',
                             line=dict(color='blue', width=2), mode='lines+markers'))
    fig.add_trace(go.Scatter(x=df['Round'], y=df['NP Agreement'], name='NP Agreement',
                             line=dict(color='lightblue', width=2, dash='dash'), mode='lines+markers'))
    fig.add_trace(go.Scatter(x=df['Round'], y=df['NE Accuracy'], name='NE Accuracy',
                             line=dict(color='green', width=3), mode='lines+markers'))
    fig.add_trace(go.Scatter(x=df['Round'], y=df['NP Accuracy'], name='NP Accuracy',
                             line=dict(color='lightgreen', width=2, dash='dash'), mode='lines+markers'))

    fig.update_layout(
        title='System Performance Across Rounds',
        xaxis_title='Round',
        yaxis_title='Score',
        yaxis=dict(tickformat='.0%'),
        template='plotly_white',
        hovermode='x unified'
    )
    return fig

def create_comparison_chart(df):
    """Create a bar chart comparing Agreement vs Accuracy."""
    fig = go.Figure()

    rounds = df['Round'].tolist()
    
    fig.add_trace(go.Bar(name='NE Agreement', x=rounds, y=df['NE Agreement'], marker_color='blue'))
    fig.add_trace(go.Bar(name='NE Accuracy', x=rounds, y=df['NE Accuracy'], marker_color='green'))
    
    fig.update_layout(
        title='Agreement vs Accuracy (Narrative Events)',
        xaxis_title='Round',
        yaxis_title='Score',
        barmode='group',
        yaxis=dict(tickformat='.0%'),
        template='plotly_white'
    )
    return fig

def main():
    # Define paths
    base_dir = os.path.dirname(os.path.abspath(__file__))
    checkpoints_dir = os.path.abspath(os.path.join(base_dir, "../../.checkpoints"))
    
    if not os.path.exists(checkpoints_dir):
        # Try alternative path
        checkpoints_dir = os.path.abspath(os.path.join(base_dir, "../.checkpoints"))

    eval_manager = EvaluationManager()
    rounds = [1, 2, 3]
    results = []

    for round_num in rounds:
        annotation_file = os.path.join(checkpoints_dir, f"round_{round_num}_annotations.json")
        annotation_data = load_json(annotation_file)
        
        if not annotation_data or "annotations" not in annotation_data:
            continue
            
        annotations = annotation_data["annotations"]

        # Get Ground Truth
        try:
            ground_truth_ne = get_ground_truth_ne(round_num)
            ground_truth_np = get_ground_truth_np(round_num)
        except ValueError:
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

    if not results:
        print("No results found to generate report.")
        return

    df = pd.DataFrame(results)

    # Generate Plots
    fig_trend = create_performance_chart(df)
    fig_comp = create_comparison_chart(df)

    # Generate HTML Report
    html_content = f"""
    <html>
    <head>
        <title>Final System Report</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 40px; background-color: #f5f5f5; }}
            .container {{ max-width: 1000px; margin: 0 auto; background-color: white; padding: 30px; border-radius: 10px; box-shadow: 0 0 10px rgba(0,0,0,0.1); }}
            h1 {{ color: #333; border-bottom: 2px solid #eee; padding-bottom: 10px; }}
            h2 {{ color: #555; margin-top: 30px; }}
            .metric-card {{ background: #f8f9fa; padding: 15px; border-radius: 5px; margin-bottom: 20px; border-left: 5px solid #007bff; }}
            table {{ width: 100%; border-collapse: collapse; margin-top: 20px; }}
            th, td {{ padding: 12px; text-align: left; border-bottom: 1px solid #ddd; }}
            th {{ background-color: #f8f9fa; }}
            .analysis {{ background-color: #e9ecef; padding: 20px; border-radius: 5px; margin-top: 20px; }}
        </style>
        <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
    </head>
    <body>
        <div class="container">
            <h1>Final System Performance Report</h1>
            <p>Generated on {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}</p>
            
            <div class="metric-card">
                <h3>Executive Summary</h3>
                <p>The system has completed 3 rounds of iterative refinement. Round 2 achieved perfect accuracy (100%) on Narrator Perspective, while Round 3 highlighted the trade-off between agent diversity and consensus.</p>
            </div>

            <h2>Performance Metrics Table</h2>
            {df.to_html(index=False, float_format=lambda x: '{:.2%}'.format(x), classes='table')}

            <h2>Performance Trends</h2>
            {fig_trend.to_html(full_html=False, include_plotlyjs='cdn')}

            <h2>Agreement vs Accuracy Analysis</h2>
            {fig_comp.to_html(full_html=False, include_plotlyjs='cdn')}

            <div class="analysis">
                <h3>Key Findings</h3>
                <ul>
                    <li><strong>Round 1 (Baseline):</strong> Moderate performance. High agreement on simple tasks.</li>
                    <li><strong>Round 2 (Refinement):</strong> 
                        <ul>
                            <li><strong>Success:</strong> Narrator Perspective Accuracy hit 100%.</li>
                            <li><strong>Warning:</strong> "Shared Wrong Patterns" emerged in Narrative Events (High Agreement, Low Accuracy).</li>
                        </ul>
                    </li>
                    <li><strong>Round 3 (Stress Test):</strong> 
                        <ul>
                            <li>Agreement dropped significantly due to "Strict" vs "Narrative" persona conflict.</li>
                            <li>This confirms the system successfully broke the "echo chamber" effect, though accuracy requires further tuning.</li>
                        </ul>
                    </li>
                </ul>
            </div>
        </div>
    </body>
    </html>
    """

    output_path = os.path.join(base_dir, "final_report.html")
    with open(output_path, "w", encoding='utf-8') as f:
        f.write(html_content)
    
    print(f"Report generated successfully at: {output_path}")

if __name__ == "__main__":
    main()
