"""Shared fixtures for the COFE test suite."""

import matplotlib

matplotlib.use("Agg")  # non-interactive backend for plotting tests

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "slow: long-running tests (parallel / end-to-end)"
    )


def make_adata(
    n_obs=40,
    n_vars=30,
    n_rhythmic=10,
    test_every=None,
    noise=0.1,
    offset=5.0,
    period=24.0,
    seed=0,
):
    """Build a small synthetic AnnData object (samples x features).

    The first ``n_rhythmic`` features are cosines of sample time with random
    phases; the remaining features are pure noise. Every feature gets a
    positive offset so that the raw data are not centred.

    Parameters
    ----------
    test_every : int or None
        if given, every ``test_every``-th sample is a test sample, so train
        and test samples are interleaved; otherwise all samples are training.
    """
    rng = np.random.default_rng(seed)
    t = rng.uniform(0.0, period, size=n_obs)
    phases = rng.uniform(0.0, 2 * np.pi, size=n_rhythmic)
    X = rng.normal(scale=noise, size=(n_obs, n_vars))
    X[:, :n_rhythmic] += np.cos(2 * np.pi * t[:, None] / period + phases[None, :])
    X[:, n_rhythmic:] += rng.normal(scale=0.5, size=(n_obs, n_vars - n_rhythmic))
    X += offset + rng.uniform(0.0, 2.0, size=(1, n_vars))

    train = np.ones(n_obs, dtype=bool)
    if test_every is not None:
        train[::test_every] = False

    obs = pd.DataFrame(
        {"time": t, "train": train}, index=[f"s{i}" for i in range(n_obs)]
    )
    var = pd.DataFrame(index=[f"g{j}" for j in range(n_vars)])
    adata = ad.AnnData(X=X.astype(np.float64), obs=obs, var=var)
    adata.uns["period"] = period
    return adata


@pytest.fixture(scope="session")
def adata_factory():
    """Factory fixture returning :func:`make_adata`."""
    return make_adata


@pytest.fixture
def raw_adata():
    """All samples are training samples."""
    return make_adata()


@pytest.fixture
def raw_adata_split():
    """75/25 train/test split with interleaved samples."""
    return make_adata(test_every=4)


@pytest.fixture
def prep_adata(raw_adata):
    """Centred and scaled all-train data."""
    from COFE import preprocess_data

    return preprocess_data(raw_adata)


@pytest.fixture
def circle_adata():
    """Noise-free rank-2 data lying exactly on a circle (known ordering).

    Feature phases are equally spaced, so the projection onto the two cyclic
    components is a circle (not an ellipse) and the recovered angle equals
    the true phase up to a rotation/reflection.
    """
    rng = np.random.default_rng(1)
    n_obs, n_vars = 50, 6
    theta = rng.uniform(0.0, 1.0, size=n_obs)
    phases = 2 * np.pi * np.arange(n_vars) / n_vars
    X = np.cos(2 * np.pi * theta[:, None] + phases[None, :])
    X = X - X.mean(axis=0)
    obs = pd.DataFrame(
        {"time": theta, "train": np.ones(n_obs, dtype=bool)},
        index=[f"s{i}" for i in range(n_obs)],
    )
    adata = ad.AnnData(X=X, obs=obs)
    adata.uns["period"] = 1.0
    return adata


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


class FakeGeneClient:
    """Stand-in for a biothings gene client: no network access."""

    def __init__(self):
        self.calls = []

    def getgenes(self, ids, as_dataframe=True, fields="symbol"):
        ids = list(ids)
        self.calls.append(ids)
        symbols = pd.Series([f"SYM_{i}" for i in ids], index=ids, dtype=object)
        return pd.DataFrame({"symbol": symbols})


@pytest.fixture
def fake_biothings(monkeypatch):
    """Patch biothings_client.get_client used by COFE.plot."""
    import COFE.plot

    client = FakeGeneClient()
    monkeypatch.setattr(COFE.plot.biothings_client, "get_client", lambda kind: client)
    return client
