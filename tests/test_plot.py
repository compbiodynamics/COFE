"""Smoke tests for COFE.plot (non-interactive backend, no network)."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from COFE import (
    cross_validate,
    estimate_phase,
    plot_circular_ordering,
    plot_cv_run,
    plot_diagnostics,
    plot_markers,
    preprocess_data,
    print_markers,
)


@pytest.fixture(scope="module")
def fitted(adata_factory):
    """A fully analysed AnnData object (preprocess -> CV -> phase)."""
    adata = preprocess_data(adata_factory(test_every=4))
    adata = cross_validate(
        adata, np.array([1.5, 3.0]), K=3, repeats=1, restarts=2, seed=1
    )
    return estimate_phase(adata)


def test_plot_circular_ordering(fitted):
    plot_circular_ordering(fitted.copy(), figsize=(9, 3))
    fig = plt.gcf()
    assert len(fig.axes) >= 3


def test_plot_circular_ordering_saves_file(fitted, tmp_path):
    out = tmp_path / "ordering.png"
    plot_circular_ordering(fitted.copy(), filename=str(out))
    assert out.exists() and out.stat().st_size > 0


def test_plot_cv_run(fitted):
    plot_cv_run(fitted.copy(), figsize=(4, 3))
    ax = plt.gcf().axes[0]
    assert ax.get_xlabel() == "sparsity parameter"


def test_plot_diagnostics(fitted):
    plot_diagnostics(fitted.copy(), figsize=(9, 3))
    assert len(plt.gcf().axes) >= 3


def test_plot_markers(fitted):
    plot_markers(fitted.copy())
    assert plt.get_fignums()


def test_print_markers_returns_nonzero_features(fitted):
    pcs = fitted.varm["PCs"]
    expected = sorted(fitted.var_names[(pcs != 0).any(axis=1)])
    markers = print_markers(fitted.copy())
    assert list(markers) == expected
    assert len(markers) < fitted.n_vars  # the sparse fit drops some features


def test_print_markers_translate(fitted, fake_biothings):
    markers = print_markers(fitted.copy(), translate=True)
    assert len(fake_biothings.calls) == 1
    assert all(m.startswith("SYM_") for m in markers)
    expected = {f"SYM_{g}" for g in print_markers(fitted.copy())}
    assert set(markers) == expected


def test_plot_markers_translate(fitted, fake_biothings):
    plot_markers(fitted.copy(), translate=True)
    assert len(fake_biothings.calls) == 1
