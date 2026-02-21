"""
Data preprocessing module for ML Security Analysis
Handles feature engineering, encoding, and train-test splitting
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def prepare_regression_features(df):
    """
    Prepare features and target for regression tasks (algorithms 41-42)

    Predicts: Security_Invest based on attack metrics and company characteristics

    Returns:
    --------
    X : np.ndarray
        Feature matrix (n_samples, n_features)
    y : np.ndarray
        Target vector (security investments)
    feature_names : list
        List of feature names for interpretation
    """
    # Select numerical features
    X = df[['Security_Breach_Att', 'Succ_Sec_Breaches', 'LOT_in_Business']].copy()

    # One-hot encode company size (Small is baseline)
    size_dummies = pd.get_dummies(df['Size'], prefix='Size', drop_first=True)
    X = pd.concat([X, size_dummies], axis=1)

    # Target variable
    y = df['Security_Invest'].values

    feature_names = ['Security_Breach_Att', 'Succ_Sec_Breaches', 'LOT_in_Business']
    if 'Size_Medium' in X.columns:
        feature_names.append('Size_Medium')
    if 'Size_Small' in X.columns:
        feature_names.append('Size_Small')

    return X.values, y, feature_names


def prepare_classification_features(df):
    """
    Prepare features and target for classification tasks (algorithms 43-50)

    Predicts: Stock_Market entry based on security metrics

    Returns:
    --------
    X : np.ndarray
        Feature matrix (n_samples, n_features)
    y : np.ndarray
        Target vector (0=No, 1=Yes)
    feature_names : list
        List of feature names for interpretation
    """
    # Binary target encoding
    y = df['Stock_Market'].map({'Yes': 1, 'No': 0}).values

    # Numerical features
    X = df[['Security_Invest', 'Security_Breach_Att', 'Succ_Sec_Breaches',
            'LOT_in_Business']].copy()

    # One-hot encode categorical features
    sector_dummies = pd.get_dummies(df['Sector'], prefix='Sector', drop_first=True)
    rating_dummies = pd.get_dummies(df['Sec_Rating'], prefix='Rating', drop_first=True)
    ceo_exp_dummies = pd.get_dummies(df['CEO_Sec_Exp'], prefix='CEO_Exp', drop_first=True)

    X = pd.concat([X, sector_dummies, rating_dummies, ceo_exp_dummies], axis=1)

    feature_names = [
        'Security_Invest', 'Security_Breach_Att', 'Succ_Sec_Breaches', 'LOT_in_Business'
    ]
    feature_names.extend(sector_dummies.columns.tolist())
    feature_names.extend(rating_dummies.columns.tolist())
    feature_names.extend(ceo_exp_dummies.columns.tolist())

    return X.values, y, feature_names


def split_and_scale(X, y, task_type='regression', random_state=42):
    """
    Split data into train/test sets and scale features

    Parameters:
    -----------
    X : np.ndarray
        Feature matrix
    y : np.ndarray
        Target vector
    task_type : str
        'regression' or 'classification' (affects stratification)
    random_state : int
        Random seed for reproducibility

    Returns:
    --------
    X_train_scaled : np.ndarray
    X_test_scaled : np.ndarray
    y_train : np.ndarray
    y_test : np.ndarray
    scaler : StandardScaler
        Fitted scaler for inverse transformation if needed
    """
    # Stratified split for classification tasks
    if task_type == 'classification':
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=random_state, stratify=y
        )
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=random_state
        )

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler
