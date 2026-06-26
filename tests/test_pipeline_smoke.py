"""
Minimal smoke tests verifying the pipeline's key reproducibility
invariants. Run with: pytest tests/ -v

These are deliberately lightweight (not a full statistical test suite) --
their purpose is to catch silent breakage (e.g. a future edit accidentally
re-introducing the clipped, zero-variance OPE column as a model target, or
a feature-leakage column slipping back into FEATURE_COLS) rather than to
re-validate the science itself, which is documented and checked in the
report.
"""
import sys
import os
import json
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

ROOT = os.path.join(os.path.dirname(__file__), '..')


def test_combined_data_exists_and_has_no_missing_values():
    df = pd.read_csv(os.path.join(ROOT, 'data/processed/combined_full.csv'))
    assert len(df) == 1080
    assert df.isna().sum().sum() == 0


def test_clipped_OPE_column_is_degenerate_documented_behaviour():
    """Confirms the documented finding that the plan's clipped OPE column
    has zero variance -- this is WHY the project uses OPE_raw_unclipped_*
    everywhere instead. If this test ever fails, it means the upstream
    data changed and every report claim referencing this fact needs review."""
    df = pd.read_csv(os.path.join(ROOT, 'data/processed/combined_full.csv'))
    assert df['OPE'].nunique() == 1, (
        "Clipped OPE column is no longer constant -- re-check whether the "
        "OPE_raw_unclipped_trueAOD substitution is still necessary and "
        "update the report if the underlying data changed."
    )


def test_feature_columns_exclude_box_model_intermediates():
    from step12_13_ml_surrogate import FEATURE_COLS
    leakage_cols = {
        'k3_NO_O3_cm3_molec_s', 'k6_OH_NO2_cm3_molec_s', 'jNO2_s1_trueAOD',
        'jO3_O1D_s1_trueAOD', 'P_O3_molec_cm3_s_trueAOD', 'L_NOx_molec_cm3_s',
        'OPE', 'OPE_raw_unclipped_trueAOD', 'Leighton_ratio_phi_trueAOD',
        'NO2_conc_molec_cm3', 'NO_conc_molec_cm3', 'OH_conc_molec_cm3',
        'O3_conc_molec_cm3_CAMS', 'HCHO_NO2_ratio', 'BL_AOD_proxy_ugm3'
    }
    assert leakage_cols.isdisjoint(set(FEATURE_COLS)), (
        "A Step 3-9 intermediate/derived column has leaked into the ML "
        "feature set -- this would make the 'surrogate model' trivial. "
        "See step12_13_ml_surrogate.py module docstring."
    )


def test_model_artifact_and_feature_columns_are_consistent():
    feat_cols = json.load(open(os.path.join(ROOT, 'models/feature_columns.json')))['FEATURE_COLS']
    import joblib
    model = joblib.load(os.path.join(ROOT, 'models/xgboost_ope_surrogate.pkl'))
    assert model.n_features_in_ == len(feat_cols)


if __name__ == '__main__':
    test_combined_data_exists_and_has_no_missing_values()
    test_clipped_OPE_column_is_degenerate_documented_behaviour()
    test_feature_columns_exclude_box_model_intermediates()
    test_model_artifact_and_feature_columns_are_consistent()
    print('All smoke tests passed.')
