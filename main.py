"""
Main execution pipeline for ML Security Analysis
Runs all 10 algorithms (41-50) on company security dataset
"""

import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.data_loader import load_data
from src.preprocessing import (
    prepare_regression_features,
    prepare_classification_features,
    split_and_scale
)
from src.model import (
    algorithm_41_simple_linear_regression,
    algorithm_42_multiple_linear_regression,
    algorithm_43_simple_logistic_regression,
    algorithm_44_multiple_logistic_regression,
    algorithm_45_48_knn_various_k,
    algorithm_49_decision_tree,
    algorithm_50_random_forest
)
from src.visualization import generate_all_figures
from src.utils import save_results_to_csv, generate_executive_summary, save_model


def main():
    print("=" * 70)
    print(" ML SECURITY ANALYSIS - Complete Pipeline Execution")
    print(" Algorithms 41-50: Regression & Classification on Company Data")
    print("=" * 70)

    # Create output directories
    os.makedirs("reports/figures", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    # Step 1: Load data
    print("\n[1/7] Loading dataset...")
    df = load_data("data/Data.csv")
    print(f"      → {len(df)} companies loaded")
    print(f"      → Sectors: {', '.join(df['Sector'].unique())}")
    print(f"      → Stock market distribution: {df['Stock_Market'].value_counts().to_dict()}")

    # Step 2: Prepare regression data
    print("\n[2/7] Preparing features for regression tasks...")
    X_reg, y_reg, reg_features = prepare_regression_features(df)
    print(f"      → Regression features: {reg_features}")
    print(f"      → Shape: {X_reg.shape}")

    # Step 3: Prepare classification data
    print("\n[3/7] Preparing features for classification tasks...")
    X_clf, y_clf, clf_features = prepare_classification_features(df)
    print(f"      → Classification features: {len(clf_features)} total")
    print(f"      → Shape: {X_clf.shape}")

    # Step 4: Run all algorithms
    print("\n[4/7] Executing machine learning algorithms...")
    results = []

    # Algorithm 41: Simple Linear Regression
    print("      → Algorithm 41: Simple Linear Regression")
    res_41 = algorithm_41_simple_linear_regression(X_reg, y_reg, reg_features)
    results.append(res_41)

    # Algorithm 42: Multiple Linear Regression
    print("      → Algorithm 42: Multiple Linear Regression")
    res_42 = algorithm_42_multiple_linear_regression(X_reg, y_reg, reg_features)
    results.append(res_42)

    # Algorithm 43: Simple Logistic Regression
    print("      → Algorithm 43: Simple Logistic Regression")
    res_43 = algorithm_43_simple_logistic_regression(X_clf, y_clf, clf_features)
    results.append(res_43)

    # Algorithm 44: Multiple Logistic Regression
    print("      → Algorithm 44: Multiple Logistic Regression")
    res_44 = algorithm_44_multiple_logistic_regression(X_clf, y_clf, clf_features)
    results.append(res_44)

    # Algorithms 45-48: kNN with various k
    print("      → Algorithms 45-48: kNN (k=1,5,10,15)")
    res_45_48 = algorithm_45_48_knn_various_k(X_clf, y_clf, clf_features)
    results.append(res_45_48)

    # Algorithm 49: Decision Tree
    print("      → Algorithm 49: Decision Tree")
    res_49 = algorithm_49_decision_tree(X_clf, y_clf, clf_features)
    results.append(res_49)

    # Algorithm 50: Random Forest
    print("      → Algorithm 50: Random Forest")
    res_50 = algorithm_50_random_forest(X_clf, y_clf, clf_features)
    results.append(res_50)

    # Step 5: Generate visualizations
    print("\n[5/7] Generating visualizations...")
    generate_all_figures(results, "reports/figures")

    # Step 6: Save results
    print("\n[6/7] Saving results...")
    save_results_to_csv(results, "reports/figures/algorithm_results.csv")
    generate_executive_summary(results, "reports/executive_summary.txt")

    # Step 7: Save best model
    print("\n[7/7] Saving best performing model...")
    # Random Forest typically performs best for this dataset
    best_model = res_50['model']
    save_model(best_model, "outputs/best_model.joblib")

    # Final summary
    print("\n" + "=" * 70)
    print(" ✅ PIPELINE EXECUTION COMPLETED SUCCESSFULLY")
    print("=" * 70)
    print(f"\n📁 Output files generated:")
    print(f"   • 7 visualization files in: reports/figures/")
    print(f"   • Algorithm results: reports/figures/algorithm_results.csv")
    print(f"   • Executive summary: reports/executive_summary.txt")
    print(f"   • Best model (Random Forest): outputs/best_model.joblib")

    # Print best results
    best_reg = max([r for r in results if 'r2' in r], key=lambda x: x['r2'])
    best_clf = max([r for r in results if 'accuracy' in r and r['algorithm_id'] != '45-48'],
                   key=lambda x: x['accuracy'])

    print(f"\n🏆 Best results:")
    print(f"   • Regression: {best_reg['name']} (R² = {best_reg['r2']:.3f})")
    print(f"   • Classification: {best_clf['name']} (Accuracy = {best_clf['accuracy']:.2%})")
    print("=" * 70)


if __name__ == "__main__":
    main()