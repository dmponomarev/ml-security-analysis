"""
Machine learning models module for ML Security Analysis
Implements all 10 algorithms (41-50) with standardized interfaces
"""

import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (r2_score, mean_squared_error,
                             accuracy_score, confusion_matrix)


# ============================================================================
# REGRESSION ALGORITHMS (41-42)
# ============================================================================

def algorithm_41_simple_linear_regression(X, y, feature_names):
    """
    Algorithm 41: Simple Linear Regression

    Question: How does business longevity affect security investments?
    Variables: LOT_in_Business (X), Security_Invest (y)

    Returns:
    --------
    dict with model results and metadata
    """
    # Extract only LOT_in_Business feature (index 2 in regression features)
    lot_index = feature_names.index('LOT_in_Business')
    X_simple = X[:, lot_index].reshape(-1, 1)

    # Split data (no scaling needed for simple regression interpretation)
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X_simple, y, test_size=0.3, random_state=42
    )

    # Train model
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Predict and evaluate
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    return {
        'algorithm_id': 41,
        'name': 'Simple Linear Regression',
        'model': model,
        'r2': r2,
        'rmse': rmse,
        'coef': model.coef_[0],
        'intercept': model.intercept_,
        'question': 'How does business longevity affect security investments?',
        'features_used': ['LOT_in_Business'],
        'target': 'Security_Invest',
        'X_test': X_test,
        'y_test': y_test,
        'y_pred': y_pred
    }


def algorithm_42_multiple_linear_regression(X, y, feature_names):
    """
    Algorithm 42: Multiple Linear Regression

    Question: Which factors jointly influence security investments?
    Variables: Security_Breach_Att, Succ_Sec_Breaches, LOT_in_Business, Size (X), Security_Invest (y)

    Returns:
    --------
    dict with model results and metadata
    """
    from sklearn.model_selection import train_test_split

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    # Train model
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Predict and evaluate
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    # Feature coefficients
    coef_dict = {name: coef for name, coef in zip(feature_names, model.coef_)}

    return {
        'algorithm_id': 42,
        'name': 'Multiple Linear Regression',
        'model': model,
        'r2': r2,
        'rmse': rmse,
        'coefficients': coef_dict,
        'question': 'Which factors jointly influence security investments?',
        'features_used': feature_names,
        'target': 'Security_Invest',
        'X_test': X_test,
        'y_test': y_test,
        'y_pred': y_pred
    }


# ============================================================================
# CLASSIFICATION ALGORITHMS (43-50)
# ============================================================================

def algorithm_43_simple_logistic_regression(X, y, feature_names):
    """
    Algorithm 43: Simple Logistic Regression

    Question: Can security investment level predict stock market entry?
    Variables: Security_Invest (X), Stock_Market (y)

    Returns:
    --------
    dict with model results and metadata
    """
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split

    # Extract only Security_Invest feature (index 0)
    invest_index = feature_names.index('Security_Invest')
    X_simple = X[:, invest_index].reshape(-1, 1)

    # Split with stratification
    X_train, X_test, y_train, y_test = train_test_split(
        X_simple, y, test_size=0.3, random_state=42, stratify=y
    )

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train model
    model = LogisticRegression(random_state=42, max_iter=1000)
    model.fit(X_train_scaled, y_train)

    # Predict and evaluate
    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)[:, 1]
    accuracy = accuracy_score(y_test, y_pred)

    return {
        'algorithm_id': 43,
        'name': 'Simple Logistic Regression',
        'model': model,
        'accuracy': accuracy,
        'question': 'Can security investment level predict stock market entry?',
        'features_used': ['Security_Invest'],
        'target': 'Stock_Market',
        'X_test': X_test,
        'y_test': y_test,
        'y_pred': y_pred,
        'y_proba': y_proba,
        'scaler': scaler
    }


def algorithm_44_multiple_logistic_regression(X, y, feature_names):
    """
    Algorithm 44: Multiple Logistic Regression

    Question: Which factors jointly determine stock market entry decision?
    Variables: Multiple security metrics (X), Stock_Market (y)

    Returns:
    --------
    dict with model results and metadata
    """
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split

    # Split with stratification
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train model
    model = LogisticRegression(random_state=42, max_iter=1000)
    model.fit(X_train_scaled, y_train)

    # Predict and evaluate
    y_pred = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)

    # Feature coefficients
    coef_dict = {name: coef for name, coef in zip(feature_names, model.coef_[0])}

    return {
        'algorithm_id': 44,
        'name': 'Multiple Logistic Regression',
        'model': model,
        'accuracy': accuracy,
        'coefficients': coef_dict,
        'question': 'Which factors jointly determine stock market entry decision?',
        'features_used': feature_names,
        'target': 'Stock_Market',
        'X_test': X_test_scaled,
        'y_test': y_test,
        'y_pred': y_pred,
        'scaler': scaler
    }


def algorithm_45_48_knn_various_k(X, y, feature_names, k_values=[1, 5, 10, 15]):
    """
    Algorithms 45-48: kNN with different k values

    Question: How do companies with similar characteristics decide on stock market entry?
    Variables: Security metrics (X), Stock_Market (y)

    Returns:
    --------
    dict with results for all k values
    """
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split

    # Split with stratification
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train models with different k values
    results = []
    models = {}

    for k in k_values:
        model = KNeighborsClassifier(n_neighbors=k)
        model.fit(X_train_scaled, y_train)

        y_pred = model.predict(X_test_scaled)
        accuracy = accuracy_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)

        results.append({
            'k': k,
            'accuracy': accuracy,
            'confusion_matrix': cm,
            'y_pred': y_pred
        })

        models[k] = model

    # Find best k
    best_result = max(results, key=lambda x: x['accuracy'])

    return {
        'algorithm_id': '45-48',
        'name': 'kNN (k=1,5,10,15)',
        'models': models,
        'results': results,
        'best_k': best_result['k'],
        'best_accuracy': best_result['accuracy'],
        'question': 'How do companies with similar characteristics decide on stock market entry?',
        'features_used': feature_names,
        'target': 'Stock_Market',
        'X_test': X_test_scaled,
        'y_test': y_test,
        'scaler': scaler
    }


def algorithm_49_decision_tree(X, y, feature_names):
    """
    Algorithm 49: Decision Tree

    Question: What rules determine stock market entry decisions?
    Variables: Security metrics (X), Stock_Market (y)

    Returns:
    --------
    dict with model results and metadata
    """
    from sklearn.model_selection import train_test_split

    # Split with stratification
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    # Train model with limited depth for interpretability
    model = DecisionTreeClassifier(max_depth=3, random_state=42)
    model.fit(X_train, y_train)

    # Predict and evaluate
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    return {
        'algorithm_id': 49,
        'name': 'Decision Tree',
        'model': model,
        'accuracy': accuracy,
        'depth': model.get_depth(),
        'n_leaves': model.get_n_leaves(),
        'question': 'What rules determine stock market entry decisions?',
        'features_used': feature_names,
        'target': 'Stock_Market',
        'X_test': X_test,
        'y_test': y_test,
        'y_pred': y_pred,
        'feature_importances': model.feature_importances_
    }


def algorithm_50_random_forest(X, y, feature_names):
    """
    Algorithm 50: Random Forest

    Question: How does an ensemble of trees improve stock market entry prediction?
    Variables: All features (X), Stock_Market (y)

    Returns:
    --------
    dict with model results and metadata
    """
    from sklearn.model_selection import train_test_split

    # Split with stratification
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    # Train model
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        random_state=42,
        class_weight='balanced'
    )
    model.fit(X_train, y_train)

    # Predict and evaluate
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    return {
        'algorithm_id': 50,
        'name': 'Random Forest',
        'model': model,
        'accuracy': accuracy,
        'n_estimators': model.n_estimators,
        'question': 'How does an ensemble of trees improve stock market entry prediction?',
        'features_used': feature_names,
        'target': 'Stock_Market',
        'X_test': X_test,
        'y_test': y_test,
        'y_pred': y_pred,
        'feature_importances': model.feature_importances_
    }