# COFE test suite

pytest-based unit tests for COFE.

## Run

```bash
pip install -e . pytest
pytest tests                 # full suite (~10 s)
pytest tests -m "not slow"   # skip parallel / end-to-end tests
```

## Layout

| File | Covers |
|---|---|
| `conftest.py` | Synthetic AnnData fixtures, Agg backend, fake biothings client (no network) |
| `test_scpca.py` | `_soft_thresh`, `_opt_thresh`, `sparse_cyclic_pca`, `sparse_cyclic_pca_masked` |
| `test_analyse.py` | `preprocess_data`, `cross_validate`, `estimate_phase`, internal helpers |
| `test_plot.py` | Plotting smoke tests, `print_markers`, gene-symbol translation |
| `test_package.py` | Public API, end-to-end preprocess → CV → phase |
