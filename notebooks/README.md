# Notebooks

This project intentionally uses plain, modular Python scripts under `src/`
rather than Jupyter notebooks, for reproducibility (deterministic
re-execution via `src/run_pipeline.py`, clean diffs in version control, and
straightforward CI/testing integration).

If you prefer an interactive, cell-by-cell exploration of the same
pipeline, each `src/stepXX_*.py` module is written to be importable and
safely re-run independently (see the module docstrings), so you can paste
its contents into a notebook cell-by-cell, or do:

```python
import sys; sys.path.insert(0, '../src')
from step10_statistical_tests import run_all
results = run_all()
```

from a notebook placed in this directory.
