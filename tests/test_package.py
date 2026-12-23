"""Package-level tests: public API and an end-to-end run."""

import importlib

import numpy as np
import pytest

import COFE


@pytest.mark.parametrize("name", COFE.__all__)
def test_public_api_importable(name):
    assert callable(getattr(COFE, name))


def test_modules_importable():
    for mod in ("COFE.analyse", "COFE.scpca", "COFE.plot"):
        importlib.import_module(mod)


@pytest.mark.slow
def test_end_to_end_recovers_phases(adata_factory):
    adata = adata_factory(n_obs=60, n_vars=40, n_rhythmic=15, test_every=4, seed=3)
    adata = COFE.preprocess_data(adata)
    adata = COFE.cross_validate(
        adata, np.array([1.5, 2.5, 4.0]), K=3, repeats=2, restarts=3, seed=0
    )
    adata = COFE.estimate_phase(adata)

    assert adata.uns["scpca"]["best_s"] in (1.5, 2.5, 4.0)
    assert "phase" in adata.obs
    # MAPE is expressed as a fraction of the period (computed on test samples)
    assert adata.uns["scpca"]["MAPE"] < 0.1
