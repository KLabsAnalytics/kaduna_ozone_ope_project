"""
OPE Analysis Helper Module
=========================

Provides convenient Python functions to use the OPE analysis scripts
from other Python code (e.g., Streamlit app).

Usage:
    from src.ope_analysis_utils import analyze_ope_ranges, find_ope_conditions
    
    # Get statistics for all OPE ranges
    stats = analyze_ope_ranges()
    
    # Find feature conditions for OPE = 10
    conditions = find_ope_conditions(model='XGBoost', target_ope=10.0)
"""

import json
import subprocess
import sys
from pathlib import Path
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional


def get_project_root() -> Path:
    """Get the project root directory."""
    return Path(__file__).parent.parent


def analyze_ope_ranges(
    output_json: str = 'reports/ope_range_statistics.json',
    output_csv: str = 'reports/model_comparison_summary.csv',
    verbose: bool = True
) -> Dict:
    """
    Run OPE statistics analysis across all ranges and models.
    
    Args:
        output_json: Path to save detailed statistics
        output_csv: Path to save model comparison summary
        verbose: Whether to print progress information
    
    Returns:
        Dictionary with analysis results
    
    Example:
        >>> stats = analyze_ope_ranges()
        >>> print(stats['data_summary'])
        {'total_samples': 216, 'min_ope': 2.24, 'max_ope': 11.11, ...}
    """
    project_root = get_project_root()
    script_path = project_root / 'src' / 'script2_ope_statistics_by_range.py'
    
    if not script_path.exists():
        raise FileNotFoundError(f"Script not found: {script_path}")
    
    if verbose:
        print(f"Running OPE range analysis...")
        print(f"  Script: {script_path}")
        print(f"  Output JSON: {output_json}")
        print(f"  Output CSV: {output_csv}")
    
    # Run script
    cmd = [sys.executable, str(script_path), '--output', output_json, '--csv_output', output_csv]
    result = subprocess.run(cmd, cwd=str(project_root), capture_output=True, text=True)
    
    if result.returncode != 0:
        raise RuntimeError(f"Script failed:\n{result.stderr}")
    
    if verbose:
        print(result.stdout)
    
    # Load and return results
    output_path = project_root / output_json
    if output_path.exists():
        with open(output_path) as f:
            results = json.load(f)
        if verbose:
            print(f"✓ Results saved to {output_path}")
        return results
    else:
        raise FileNotFoundError(f"Output file not created: {output_path}")


def find_ope_conditions(
    model: str = 'XGBoost',
    target_ope: float = 10.0,
    output_json: str = 'reports/ope_conditions.json',
    verbose: bool = True
) -> Dict:
    """
    Find feature input conditions that produce a target OPE value.
    
    Args:
        model: Model to use ('Ridge', 'RandomForest', 'XGBoost', 'GaussianProcess', 
               'MLP_NeuralNet', or 'XGBoost_PhysicsGuided')
        target_ope: Target OPE value to find (e.g., 10.0)
        output_json: Path to save results
        verbose: Whether to print progress information
    
    Returns:
        Dictionary with optimized feature values and achieved OPE
    
    Example:
        >>> conditions = find_ope_conditions(model='XGBoost', target_ope=5.0)
        >>> print(f"Achieved OPE: {conditions['achieved_ope']:.4f}")
        >>> print(f"Target OPE: {conditions['target_ope']:.4f}")
        >>> for feat, val in conditions['feature_values'].items():
        ...     print(f"{feat}: {val:.6f}")
    """
    project_root = get_project_root()
    script_path = project_root / 'src' / 'script1_find_ope_10_conditions.py'
    
    if not script_path.exists():
        raise FileNotFoundError(f"Script not found: {script_path}")
    
    if verbose:
        print(f"Finding feature conditions for OPE = {target_ope}...")
        print(f"  Model: {model}")
        print(f"  Script: {script_path}")
        print(f"  Output: {output_json}")
    
    # Run script
    cmd = [
        sys.executable, str(script_path),
        '--model', model,
        '--target_ope', str(target_ope),
        '--output', output_json
    ]
    result = subprocess.run(cmd, cwd=str(project_root), capture_output=True, text=True)
    
    if result.returncode != 0:
        raise RuntimeError(f"Script failed:\n{result.stderr}")
    
    if verbose:
        print(result.stdout)
    
    # Load and return results
    output_path = project_root / output_json
    if output_path.exists():
        with open(output_path) as f:
            results = json.load(f)
        if verbose:
            print(f"✓ Results saved to {output_path}")
        return results
    else:
        raise FileNotFoundError(f"Output file not created: {output_path}")


def load_model_comparison(csv_path: str = 'reports/model_comparison_summary.csv') -> pd.DataFrame:
    """
    Load the model comparison summary CSV.
    
    Args:
        csv_path: Path to model comparison CSV
    
    Returns:
        DataFrame with model rankings
    
    Example:
        >>> df = load_model_comparison()
        >>> print(df[['Model', 'R²', 'MAE', 'RMSE']].to_string())
    """
    project_root = get_project_root()
    full_path = project_root / csv_path
    
    if not full_path.exists():
        raise FileNotFoundError(f"File not found: {full_path}")
    
    df = pd.read_csv(full_path)
    return df.sort_values('R²', ascending=False)


def load_range_statistics(json_path: str = 'reports/ope_range_statistics.json') -> Dict:
    """
    Load the detailed range statistics JSON.
    
    Args:
        json_path: Path to range statistics JSON
    
    Returns:
        Dictionary with statistics by model and OPE range
    
    Example:
        >>> stats = load_range_statistics()
        >>> xgb_stats = stats['models']['XGBoost']
        >>> print(f"Number of ranges: {len(xgb_stats['range_statistics'])}")
    """
    project_root = get_project_root()
    full_path = project_root / json_path
    
    if not full_path.exists():
        raise FileNotFoundError(f"File not found: {full_path}")
    
    with open(full_path) as f:
        return json.load(f)


def get_best_model_for_range(ope_min: float, ope_max: float) -> Tuple[str, float]:
    """
    Find the best performing model for a specific OPE range.
    
    Args:
        ope_min: Minimum OPE value
        ope_max: Maximum OPE value
    
    Returns:
        Tuple of (model_name, r2_score)
    
    Example:
        >>> model, r2 = get_best_model_for_range(5.0, 6.0)
        >>> print(f"Best model for OPE [5,6): {model} (R² = {r2:.4f})")
    """
    stats = load_range_statistics()
    
    best_model = None
    best_r2 = -np.inf
    range_str = f"[{ope_min:.1f}, {ope_max:.1f})"
    
    for model_name, model_data in stats['models'].items():
        for range_stat in model_data['range_statistics']:
            if range_stat['ope_range'] == range_str:
                if range_stat['r_squared'] > best_r2:
                    best_r2 = range_stat['r_squared']
                    best_model = model_name
    
    if best_model is None:
        raise ValueError(f"No data found for range [{ope_min}, {ope_max})")
    
    return best_model, best_r2


def get_model_performance_summary() -> Dict[str, Dict]:
    """
    Get quick performance summary for all models.
    
    Returns:
        Dictionary with model performance metrics
    
    Example:
        >>> summary = get_model_performance_summary()
        >>> for model, metrics in summary.items():
        ...     print(f"{model}: R² = {metrics['r_squared']:.4f}")
    """
    df = load_model_comparison()
    
    summary = {}
    for _, row in df.iterrows():
        summary[row['Model']] = {
            'r_squared': float(row['R²']),
            'mae': float(row['MAE']),
            'rmse': float(row['RMSE']),
            'mape_percent': float(row['MAPE%']),
            'bias': float(row['Bias']),
            'median_error': float(row['Median Error']),
            'percentile_90_error': float(row['90th %ile Error'])
        }
    
    return summary


def print_model_rankings():
    """Print model rankings to console."""
    df = load_model_comparison()
    print("\nModel Rankings (Test Set):")
    print("=" * 80)
    print(df[['Model', 'R²', 'MAE', 'RMSE', 'MAPE%']].to_string(index=False))
    print("=" * 80)


def print_range_analysis(model: str = 'XGBoost'):
    """Print analysis for a specific model across all ranges."""
    stats = load_range_statistics()
    
    if model not in stats['models']:
        raise ValueError(f"Model '{model}' not found. Available: {list(stats['models'].keys())}")
    
    print(f"\nOPE Range Analysis for {model}:")
    print("=" * 70)
    print(f"{'OPE Range':<20} {'N':>6} {'MAE':>10} {'RMSE':>10} {'MAPE%':>10} {'R²':>10}")
    print("-" * 70)
    
    model_stats = stats['models'][model]
    for range_stat in model_stats['range_statistics']:
        print(
            f"{range_stat['ope_range']:<20} "
            f"{range_stat['n_samples']:>6d} "
            f"{range_stat['mae']:>10.4f} "
            f"{range_stat['rmse']:>10.4f} "
            f"{range_stat['mape_pct']:>10.2f} "
            f"{range_stat['r_squared']:>10.4f}"
        )
    
    overall = model_stats['overall_statistics']
    print("-" * 70)
    print(
        f"{'OVERALL':<20} "
        f"{overall['n_samples']:>6d} "
        f"{overall['mae']:>10.4f} "
        f"{overall['rmse']:>10.4f} "
        f"{overall['mape_pct']:>10.2f} "
        f"{overall['r_squared']:>10.4f}"
    )
    print("=" * 70)


if __name__ == '__main__':
    # Demo usage
    print("OPE Analysis Utilities Demo\n")
    
    # Run range analysis
    print("1. Running range statistics analysis...")
    try:
        stats = analyze_ope_ranges(verbose=True)
        print(f"✓ Loaded {len(stats['models'])} models\n")
    except Exception as e:
        print(f"✗ Error: {e}\n")
    
    # Show model rankings
    print("2. Model rankings:")
    try:
        print_model_rankings()
        print()
    except Exception as e:
        print(f"✗ Error: {e}\n")
    
    # Show range analysis for best model
    print("3. XGBoost range analysis:")
    try:
        print_range_analysis('XGBoost')
        print()
    except Exception as e:
        print(f"✗ Error: {e}\n")
    
    # Find feature conditions
    print("4. Finding feature conditions for OPE = 5...")
    try:
        conditions = find_ope_conditions(model='XGBoost', target_ope=5.0, verbose=True)
        print(f"✓ Optimization complete!")
        print(f"  Target OPE: {conditions['target_ope']}")
        print(f"  Achieved OPE: {conditions['achieved_ope']:.6f}")
        print(f"  Error: {conditions['error_from_target']:.6f}\n")
    except Exception as e:
        print(f"✗ Error: {e}\n")
