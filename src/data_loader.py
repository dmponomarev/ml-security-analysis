"""
Data loading module for ML Security Analysis project
Handles CSV file loading and basic validation
"""

import os
import pandas as pd


def load_data(filepath):
    """
    Load dataset from CSV file with validation
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found: {filepath}")

    df = pd.read_csv(filepath)

    # Validate required columns
    required_columns = [
        'Sector', 'CEO_Gender', 'Size', 'Security_Invest',
        'Security_Breach_Att', 'Succ_Sec_Breaches', 'Sec_Rating',
        'CEO_Sec_Exp', 'LOT_in_Business', 'Stock_Market'
    ]

    missing_cols = [col for col in required_columns if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    print(f"✓ Loaded {len(df)} records from {filepath}")
    return df