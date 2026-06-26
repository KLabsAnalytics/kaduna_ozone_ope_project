"""
Master pipeline runner for Steps 10-14 (statistical testing, sensitivity
analysis, ML surrogate modeling, SHAP interpretability, and figures).

Run from the project root:
    python src/run_pipeline.py

Prerequisite: data/processed/combined_full.csv must already exist.
"""
import subprocess
import sys
import os

STEPS = [
    ('Step 10: Statistical testing', 'src/step10_statistical_tests.py'),
    ('Step 11: OAT sensitivity analysis', 'src/step11_oat_sensitivity.py'),
    ('Step 12-13: ML surrogate modeling', 'src/step12_13_ml_surrogate.py'),
    ('Step 13: SHAP interpretability', 'src/step13_shap_analysis.py'),
    ('Step 14a: Required figures (part 1)', 'src/step14_figures_part1.py'),
    ('Step 14b: Required figures + ML diagnostics (part 2)', 'src/step14_figures_part2.py'),
]


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.chdir(root)

    data_path = os.path.join(root, 'data', 'processed', 'combined_full.csv')
    if not os.path.exists(data_path):
        print(f'ERROR: required input file not found: {data_path}')
        print('This file is the output of the prior EDA pipeline and must be '
              'present before running Steps 10-14.')
        sys.exit(1)

    for label, script in STEPS:
        print(f'\n{"="*70}\n{label}\n{"="*70}')
        result = subprocess.run([sys.executable, script], cwd=root)
        if result.returncode != 0:
            print(f'FAILED at: {label}')
            sys.exit(result.returncode)

    print('\nAll steps completed successfully.')
    print('Outputs: data/processed/*.json, models/*.pkl, figures/*.png')


if __name__ == '__main__':
    main()
