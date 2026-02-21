"""
Visualization module for ML Security Analysis
Creates publication-quality figures for all algorithms
"""

import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.tree import plot_tree

# Set global style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 11
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['legend.fontsize'] = 11


def plot_algorithm_41(result, output_path):
    """Create visualization for Algorithm 41: Simple Linear Regression"""
    plt.figure(figsize=(10, 6))
    plt.scatter(result['X_test'], result['y_test'],
                color='blue', alpha=0.7, s=80, label='Actual data')
    plt.plot(result['X_test'], result['y_pred'],
             color='red', linewidth=2.5,
             label=f'Regression line (R²={result["r2"]:.3f})')
    plt.xlabel('Years in Business', fontsize=13, fontweight='bold')
    plt.ylabel('Security Investment (thousand $)', fontsize=13, fontweight='bold')
    plt.title('Algorithm 41: Simple Linear Regression\nBusiness Longevity → Security Investment',
              fontsize=14, fontweight='bold', pad=15)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_algorithm_42(result, output_path):
    """Create visualization for Algorithm 42: Multiple Linear Regression"""
    plt.figure(figsize=(10, 6))
    plt.scatter(result['y_test'], result['y_pred'],
                alpha=0.7, s=80, color='purple')
    plt.plot([result['y_test'].min(), result['y_test'].max()],
             [result['y_test'].min(), result['y_test'].max()],
             'r--', lw=2, label='Perfect prediction')
    plt.xlabel('Actual Security Investment (thousand $)', fontsize=13, fontweight='bold')
    plt.ylabel('Predicted Security Investment (thousand $)', fontsize=13, fontweight='bold')
    plt.title(f'Algorithm 42: Multiple Linear Regression\nR² = {result["r2"]:.3f}',
              fontsize=14, fontweight='bold', pad=15)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_algorithm_43(result, output_path):
    """Create visualization for Algorithm 43: Simple Logistic Regression"""
    # Generate probability curve
    X_range = np.linspace(result['X_test'].min(), result['X_test'].max(), 300).reshape(-1, 1)
    X_range_scaled = result['scaler'].transform(X_range)
    probs = result['model'].predict_proba(X_range_scaled)[:, 1]

    plt.figure(figsize=(10, 6))
    plt.scatter(result['X_test'], result['y_test'],
                c=result['y_test'], cmap='bwr', alpha=0.7, s=80)
    plt.plot(X_range, probs, color='green', linewidth=2.5,
             label=f'Probability curve (Accuracy={result["accuracy"]:.2%})')
    plt.axhline(0.5, color='gray', linestyle='--', alpha=0.5, label='Decision threshold')
    plt.xlabel('Security Investment (thousand $)', fontsize=13, fontweight='bold')
    plt.ylabel('Probability of Stock Market Entry', fontsize=13, fontweight='bold')
    plt.title('Algorithm 43: Simple Logistic Regression\nSecurity Investment → Stock Market',
              fontsize=14, fontweight='bold', pad=15)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_algorithm_44(result, output_path):
    """Create visualization for Algorithm 44: Multiple Logistic Regression"""
    # Get top 6 features by absolute coefficient
    coef_df = sorted(result['coefficients'].items(),
                     key=lambda x: abs(x[1]), reverse=True)[:6]
    features, coefs = zip(*coef_df)

    plt.figure(figsize=(10, 6))
    colors = ['green' if c > 0 else 'red' for c in coefs]
    plt.barh(features, coefs, color=colors, alpha=0.8, edgecolor='black', linewidth=1.2)
    plt.xlabel('Logistic Regression Coefficient', fontsize=13, fontweight='bold')
    plt.title('Algorithm 44: Multiple Logistic Regression\nTop 6 Features for Stock Market Entry',
              fontsize=14, fontweight='bold', pad=15)
    plt.axvline(0, color='black', linewidth=1.5)
    plt.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_algorithms_45_48(result, output_path):
    """Create visualization for Algorithms 45-48: kNN with various k"""
    plt.figure(figsize=(14, 10))

    for i, res in enumerate(result['results'], 1):
        plt.subplot(2, 2, i)
        cm = res['confusion_matrix']
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['Not on Market', 'On Market'],
                    yticklabels=['Not on Market', 'On Market'],
                    annot_kws={"size": 14, "weight": "bold"})
        plt.title(f'kNN (k={res["k"]})\nAccuracy: {res["accuracy"]:.2%}',
                  fontsize=13, fontweight='bold', pad=10)
        plt.ylabel('Actual', fontsize=11)
        plt.xlabel('Predicted', fontsize=11)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_algorithm_49(result, output_path, feature_names):
    """Create visualization for Algorithm 49: Decision Tree"""
    plt.figure(figsize=(18, 9))
    plot_tree(result['model'],
              feature_names=feature_names,
              class_names=['Not on Market', 'On Market'],
              filled=True,
              rounded=True,
              fontsize=10)
    plt.title('Algorithm 49: Decision Tree (Max Depth=3)\nRules for Stock Market Entry',
              fontsize=16, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_algorithm_50(result, output_path, feature_names):
    """Create visualization for Algorithm 50: Random Forest"""
    # Get top 8 features by importance
    importances = result['feature_importances']
    indices = np.argsort(importances)[::-1][:8]
    top_features = [feature_names[i] for i in indices]
    top_importances = importances[indices]

    plt.figure(figsize=(12, 7))
    # Convert lists to numpy arrays for seaborn compatibility
    sns.barplot(x=np.array(top_importances), y=np.array(top_features),
                palette='viridis', edgecolor='black', linewidth=1.2)
    plt.xlabel('Feature Importance', fontsize=14, fontweight='bold')
    plt.ylabel('Feature', fontsize=14, fontweight='bold')
    plt.title('Algorithm 50: Random Forest\nTop 8 Features for Stock Market Entry Prediction',
              fontsize=15, fontweight='bold', pad=20)
    plt.grid(axis='x', alpha=0.4)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def generate_all_figures(results, output_dir):
    """
    Generate all required figures for the report

    Parameters:
    -----------
    results : list
        List of result dictionaries from all algorithms
    output_dir : str
        Directory to save figures
    """
    os.makedirs(output_dir, exist_ok=True)

    for result in results:
        algo_id = result['algorithm_id']

        if algo_id == 41:
            plot_algorithm_41(result, os.path.join(output_dir, 'fig_41_linear_reg.png'))
        elif algo_id == 42:
            plot_algorithm_42(result, os.path.join(output_dir, 'fig_42_multi_linear.png'))
        elif algo_id == 43:
            plot_algorithm_43(result, os.path.join(output_dir, 'fig_43_logistic.png'))
        elif algo_id == 44:
            plot_algorithm_44(result, os.path.join(output_dir, 'fig_44_multi_logistic.png'))
        elif algo_id == '45-48':
            plot_algorithms_45_48(result, os.path.join(output_dir, 'fig_45_48_knn.png'))
        elif algo_id == 49:
            # Need feature names for tree visualization
            feature_names = result['features_used']
            plot_algorithm_49(result, os.path.join(output_dir, 'fig_49_decision_tree.png'), feature_names)
        elif algo_id == 50:
            feature_names = result['features_used']
            plot_algorithm_50(result, os.path.join(output_dir, 'fig_50_random_forest.png'), feature_names)

    print(f"✓ Generated 7 figures in {output_dir}")