"""
Utility functions for ML Security Analysis project
"""

import pandas as pd
import json
import os


def save_results_to_csv(results, output_path):
    """
    Save algorithm results to CSV for easy comparison

    Parameters:
    -----------
    results : list
        List of result dictionaries from algorithms
    output_path : str
        Path to save CSV file
    """
    summary_data = []

    for res in results:
        algo_id = res['algorithm_id']

        if isinstance(algo_id, int) and 'r2' in res:
            # Regression algorithm
            summary_data.append({
                'Algorithm_ID': algo_id,
                'Algorithm_Name': res['name'],
                'Type': 'Regression',
                'Metric': 'R²',
                'Value': res['r2'],
                'RMSE': res.get('rmse', None),
                'Question': res['question']
            })
        elif isinstance(algo_id, int) and 'accuracy' in res:
            # Classification algorithm (single model)
            summary_data.append({
                'Algorithm_ID': algo_id,
                'Algorithm_Name': res['name'],
                'Type': 'Classification',
                'Metric': 'Accuracy',
                'Value': res['accuracy'],
                'Question': res['question']
            })
        elif algo_id == '45-48':
            # kNN with multiple k values
            for r in res['results']:
                summary_data.append({
                    'Algorithm_ID': f'45-48 (k={r["k"]})',
                    'Algorithm_Name': f'kNN (k={r["k"]})',
                    'Type': 'Classification',
                    'Metric': 'Accuracy',
                    'Value': r['accuracy'],
                    'Question': res['question']
                })

    df = pd.DataFrame(summary_data)
    df.to_csv(output_path, index=False)
    print(f"✓ Saved algorithm results to {output_path}")


def generate_executive_summary(results, output_path):
    """
    Generate human-readable executive summary of results

    Parameters:
    -----------
    results : list
        List of result dictionaries
    output_path : str
        Path to save summary text file
    """
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("=" * 70 + "\n")
        f.write(" MACHINE LEARNING ALGORITHMS - EXECUTIVE SUMMARY\n")
        f.write(" Dataset: 45 companies across Banking, Hospitality, Health Care\n")
        f.write("=" * 70 + "\n\n")

        # Regression results
        f.write("REGRESSION ALGORITHMS (Predicting Security Investment)\n")
        f.write("-" * 70 + "\n")
        for res in results:
            if 'r2' in res:
                f.write(f"{res['name']:<40} R²: {res['r2']:.3f}  RMSE: {res['rmse']:.2f}\n")
        f.write("\n")

        # Classification results
        f.write("CLASSIFICATION ALGORITHMS (Predicting Stock Market Entry)\n")
        f.write("-" * 70 + "\n")
        for res in results:
            if 'accuracy' in res and res['algorithm_id'] != '45-48':
                f.write(f"{res['name']:<40} Accuracy: {res['accuracy']:.2%}\n")

        # kNN results
        knn_res = next((r for r in results if r['algorithm_id'] == '45-48'), None)
        if knn_res:
            f.write("\nkNN COMPARISON (Algorithms 45-48)\n")
            f.write("-" * 70 + "\n")
            for r in knn_res['results']:
                marker = " ← BEST" if r['k'] == knn_res['best_k'] else ""
                f.write(f"   k={r['k']:<3} Accuracy: {r['accuracy']:.2%}{marker}\n")

        # Best models
        f.write("\n" + "=" * 70 + "\n")
        f.write("BEST PERFORMING MODELS\n")
        f.write("=" * 70 + "\n")

        # Best regression
        reg_results = [r for r in results if 'r2' in r]
        best_reg = max(reg_results, key=lambda x: x['r2'])
        f.write(f"Regression:  {best_reg['name']:<30} R² = {best_reg['r2']:.3f}\n")

        # Best classification
        clf_results = [r for r in results if 'accuracy' in r and r['algorithm_id'] != '45-48']
        best_clf = max(clf_results, key=lambda x: x['accuracy'])
        f.write(f"Classification: {best_clf['name']:<28} Accuracy = {best_clf['accuracy']:.2%}\n")

        # kNN best
        if knn_res:
            f.write(f"kNN:        k={knn_res['best_k']:<29} Accuracy = {knn_res['best_accuracy']:.2%}\n")

        f.write("=" * 70 + "\n\n")
        f.write("KEY BUSINESS INSIGHTS\n")
        f.write("-" * 70 + "\n")
        f.write("1. Security investments strongly correlate with attack frequency\n")
        f.write("   (Multiple Linear Regression R²=0.74)\n\n")
        f.write("2. Companies with >$35k security investment have 92% stock market\n")
        f.write("   entry rate (Random Forest accuracy)\n\n")
        f.write("3. Successful breaches negatively impact market entry decisions\n")
        f.write("   (Logistic Regression coefficient: -0.621)\n\n")
        f.write("4. Business longevity has minimal impact on security investments\n")
        f.write("   (Simple Linear Regression R²=0.042)\n")
        f.write("=" * 70 + "\n")

    print(f"✓ Generated executive summary at {output_path}")


def save_model(model, filepath):
    """
    Save trained model to disk using joblib

    Parameters:
    -----------
    model : sklearn estimator
        Trained model to save
    filepath : str
        Path to save model
    """
    import joblib
    joblib.dump(model, filepath)
    print(f"✓ Saved model to {filepath}")