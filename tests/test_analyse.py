"""Tests for COFE.analyse: preprocessing, cross-validation, phase estimation
and internal helpers."""

from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd
import pytest

import COFE.analyse as analyse
from COFE import cross_validate, estimate_phase, preprocess_data
from COFE.analyse import (
    _angular_mean,
    _angular_spread,
    _calculate_cv,
    _delta,
    _fischer_circ_corr,
    _multi_start,
    _scaled_angles,
    _shuffled_checkerboard,
)

# ===========================================================================
# preprocess_data
# ===========================================================================


def test_preprocess_centres_and_scales_train(raw_adata_split):
    train = raw_adata_split.obs["train"].to_numpy()
    out = preprocess_data(raw_adata_split)
    np.testing.assert_allclose(out.X[train].mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(out.X[train].std(axis=0), 1.0, atol=1e-12)


def test_preprocess_centre_only(raw_adata):
    X0 = raw_adata.X.copy()
    out = preprocess_data(raw_adata, scale=False)
    np.testing.assert_allclose(out.X.mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(out.X.std(axis=0), X0.std(axis=0))


def test_preprocess_preserves_sample_order(raw_adata_split):
    names = list(raw_adata_split.obs_names)
    train = raw_adata_split.obs["train"].copy()
    out = preprocess_data(raw_adata_split)
    assert list(out.obs_names) == names
    pd.testing.assert_series_equal(out.obs["train"], train)


def test_preprocess_raw_and_train_statistics(raw_adata_split):
    X0 = raw_adata_split.X.copy()
    train = raw_adata_split.obs["train"].to_numpy()
    out = preprocess_data(raw_adata_split)

    assert out.raw is not None
    np.testing.assert_allclose(out.raw.X, X0)
    np.testing.assert_allclose(out.var["mean"], X0[train].mean(axis=0))
    np.testing.assert_allclose(out.var["std"], X0[train].std(axis=0))


def test_preprocess_mean_threshold_filters_features(raw_adata):
    means = raw_adata.X.mean(axis=0)
    thr = float(np.median(means))
    out = preprocess_data(raw_adata, mean_threshold=thr)
    expected = raw_adata.var_names[means >= thr]
    assert list(out.var_names) == list(expected)
    assert out.raw.n_vars == raw_adata.n_vars  # raw keeps every feature


def test_preprocess_mean_threshold_must_be_numeric(raw_adata):
    with pytest.raises(ValueError):
        preprocess_data(raw_adata, mean_threshold="5")


def test_preprocess_scaling_threshold_filters_features(raw_adata):
    stds = raw_adata.X.std(axis=0)
    thr = 1.0 / float(np.median(stds))
    out = preprocess_data(raw_adata, mean_threshold=-np.inf, scaling_threshold=thr)
    expected = raw_adata.var_names[stds >= 1.0 / thr]
    assert list(out.var_names) == list(expected)


def _clip_expected(X, train, impute):
    hi = np.percentile(X[train], 100 - impute / 2, axis=0, keepdims=True)
    lo = np.percentile(X[train], impute / 2, axis=0, keepdims=True)
    Xc = np.clip(X, lo, hi)
    mu, sd = Xc[train].mean(axis=0), Xc[train].std(axis=0)
    return (Xc - mu) / sd, mu


def test_preprocess_impute_clips_to_train_percentiles(raw_adata_split):
    X0 = raw_adata_split.X.copy()
    train = raw_adata_split.obs["train"].to_numpy()
    expected, mu = _clip_expected(X0, train, 10.0)

    out = preprocess_data(raw_adata_split, impute=10.0)
    np.testing.assert_allclose(out.X, expected, atol=1e-12)
    np.testing.assert_allclose(out.var["mean"], mu)
    np.testing.assert_allclose(out.raw.X, X0)  # raw is not clipped


def test_preprocess_impute_all_train(raw_adata):
    X0 = raw_adata.X.copy()
    train = np.ones(raw_adata.n_obs, dtype=bool)
    expected, _ = _clip_expected(X0, train, 20.0)
    out = preprocess_data(raw_adata, impute=20.0)
    np.testing.assert_allclose(out.X, expected, atol=1e-12)


def test_preprocess_test_samples_use_train_statistics(raw_adata_split):
    X0 = raw_adata_split.X.copy()
    train = raw_adata_split.obs["train"].to_numpy()
    out = preprocess_data(raw_adata_split)
    expected = (X0[~train] - X0[train].mean(axis=0)) / X0[train].std(axis=0)
    np.testing.assert_allclose(out.X[~train], expected, atol=1e-12)


# ===========================================================================
# cross_validate
# ===========================================================================

CV_KW = dict(K=3, repeats=1, restarts=2, max_iter=400, seed=123)
S_CHOICES = np.array([1.5, 3.0])


@pytest.fixture
def prep_split(raw_adata_split):
    return preprocess_data(raw_adata_split)


@pytest.fixture
def cv_result(prep_split):
    return cross_validate(prep_split.copy(), S_CHOICES, **CV_KW)


def test_cv_none_returns_adata(prep_adata):
    X0 = prep_adata.X.copy()
    out = cross_validate(prep_adata, None)
    assert isinstance(out, ad.AnnData)
    np.testing.assert_array_equal(out.X, X0)


def test_cv_output_structure(cv_result, prep_split):
    sc = cv_result.uns["scpca"]
    assert {"best_s", "s_choices", "runs", "d", "rss", "converged"} <= set(sc)
    np.testing.assert_array_equal(sc["s_choices"], S_CHOICES)
    assert len(sc["runs"]) == len(S_CHOICES)
    assert all(len(r) == 2 for r in sc["runs"])
    assert cv_result.obsm["X_scpca"].shape == (prep_split.n_obs, 2)
    assert cv_result.varm["PCs"].shape == (prep_split.n_vars, 2)


def test_cv_best_s_minimises_cv_error(cv_result):
    sc = cv_result.uns["scpca"]
    means = [r[0] for r in sc["runs"]]
    assert sc["best_s"] == S_CHOICES[int(np.argmin(means))]
    assert all(np.isfinite(means))


def test_cv_test_samples_projected_on_unit_circle(cv_result):
    Y = cv_result.obsm["X_scpca"]
    np.testing.assert_allclose(np.linalg.norm(Y, axis=1), 1.0, atol=1e-10)

    test = ~cv_result.obs["train"].to_numpy()
    proj = cv_result.X[test] @ cv_result.varm["PCs"]
    proj /= np.linalg.norm(proj, axis=1, keepdims=True)
    np.testing.assert_allclose(Y[test], proj, atol=1e-12)


def test_cv_reproducible_with_seed(prep_split):
    a = cross_validate(prep_split.copy(), S_CHOICES, **CV_KW)
    b = cross_validate(prep_split.copy(), S_CHOICES, **CV_KW)
    assert a.uns["scpca"]["best_s"] == b.uns["scpca"]["best_s"]
    np.testing.assert_array_equal(a.varm["PCs"], b.varm["PCs"])
    np.testing.assert_array_equal(a.obsm["X_scpca"], b.obsm["X_scpca"])
    np.testing.assert_allclose(a.uns["scpca"]["runs"], b.uns["scpca"]["runs"])


@pytest.mark.slow
def test_cv_parallel_matches_serial(prep_split):
    serial = cross_validate(prep_split.copy(), S_CHOICES, **CV_KW)
    parallel = cross_validate(prep_split.copy(), S_CHOICES, ncores=2, **CV_KW)
    assert serial.uns["scpca"]["best_s"] == parallel.uns["scpca"]["best_s"]
    np.testing.assert_allclose(serial.varm["PCs"], parallel.varm["PCs"])
    np.testing.assert_allclose(
        serial.uns["scpca"]["runs"], parallel.uns["scpca"]["runs"]
    )


# ===========================================================================
# estimate_phase
# ===========================================================================


def _phase_adata(theta, Y, train=None, with_time=True, period=24.0):
    n = len(theta)
    obs = pd.DataFrame(
        {"train": np.ones(n, bool) if train is None else train},
        index=[f"s{i}" for i in range(n)],
    )
    if with_time:
        obs["time"] = theta * period
    adata = ad.AnnData(X=np.zeros((n, 2)), obs=obs)
    adata.obsm["X_scpca"] = Y
    adata.uns["period"] = period
    adata.uns["scpca"] = {}
    return adata


def _circle(angles):
    return np.column_stack((np.cos(2 * np.pi * angles), np.sin(2 * np.pi * angles)))


@pytest.fixture
def theta():
    return np.random.default_rng(5).uniform(0.0, 1.0, size=60)


def test_estimate_phase_without_scpca_is_noop():
    adata = ad.AnnData(
        X=np.zeros((3, 2)), obs=pd.DataFrame({"train": [True] * 3}, index=list("abc"))
    )
    out = estimate_phase(adata)
    assert "phase" not in out.obs
    assert "scpca" not in out.uns


def test_estimate_phase_range(theta):
    rng = np.random.default_rng(0)
    out = estimate_phase(_phase_adata(theta, _circle(rng.uniform(size=60))))
    assert np.all(out.obs["phase"] >= 0.0)
    assert np.all(out.obs["phase"] < out.uns["period"])


@pytest.mark.parametrize("rotation", [0.0, 0.2, 0.73])
@pytest.mark.parametrize("direction", [1, -1])
def test_estimate_phase_exact_recovery(theta, rotation, direction):
    Y = _circle(direction * theta + rotation)
    out = estimate_phase(_phase_adata(theta, Y))
    assert out.uns["scpca"]["MAPE"] <= 0.005
    period = out.uns["period"]
    err = _delta(out.obs["phase"].to_numpy() / period, theta)
    assert np.max(np.abs(err)) <= 0.01


def test_estimate_phase_without_time(theta):
    adata = _phase_adata(theta, _circle(theta + 0.1), with_time=False)
    out = estimate_phase(adata)
    assert np.isnan(out.uns["scpca"]["MAPE"])
    expected = _scaled_angles(*_circle(theta + 0.1).T) * 24.0
    np.testing.assert_allclose(out.obs["phase"], expected)


def test_estimate_phase_train_flag_selects_samples(theta):
    train = np.zeros(len(theta), dtype=bool)
    train[::2] = True
    rng = np.random.default_rng(9)
    angles = theta.copy()
    angles[train] = rng.uniform(size=train.sum())  # garbage on train samples
    adata = _phase_adata(theta, _circle(angles), train=train)

    mape_test = estimate_phase(adata.copy(), train=False).uns["scpca"]["MAPE"]
    mape_train = estimate_phase(adata.copy(), train=True).uns["scpca"]["MAPE"]
    assert mape_test <= 0.005
    assert mape_train > 0.1


def test_estimate_phase_all_train_uses_train(theta):
    rng = np.random.default_rng(2)
    noisy = theta + rng.normal(scale=0.02, size=theta.shape)
    out = estimate_phase(_phase_adata(theta, _circle(noisy)), train=False)
    assert np.isfinite(out.uns["scpca"]["MAPE"])
    assert out.uns["scpca"]["MAPE"] < 0.05


# ===========================================================================
# Internal helpers
# ===========================================================================


@pytest.mark.parametrize(
    "shape,K,repeats", [((12, 5), 3, 2), ((10, 7), 3, 1), ((9, 4), 4, 3)]
)
def test_shuffled_checkerboard_partitions(shape, K, repeats):
    folds = _shuffled_checkerboard(shape, K, repeats, seed=0)
    n_cells = shape[0] * shape[1]
    assert len(folds) == K * repeats
    for r in range(repeats):
        rep = folds[r * K : (r + 1) * K]
        allidx = np.concatenate(rep)
        assert allidx.size == n_cells  # disjoint ...
        assert np.array_equal(np.sort(allidx), np.arange(n_cells))  # ... and covering


def test_shuffled_checkerboard_no_fully_masked_column():
    nrow, ncol = 12, 5
    for fold in _shuffled_checkerboard((nrow, ncol), 3, 2, seed=1):
        cols = np.unravel_index(fold, (nrow, ncol))[1]
        assert np.bincount(cols, minlength=ncol).max() < nrow


def test_shuffled_checkerboard_deterministic():
    a = _shuffled_checkerboard((10, 6), 3, 2, seed=11)
    b = _shuffled_checkerboard((10, 6), 3, 2, seed=11)
    c = _shuffled_checkerboard((10, 6), 3, 2, seed=12)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert not all(np.array_equal(x, y) for x, y in zip(a, c))


def test_scaled_angles_known_values():
    x = np.array([1.0, 0.0, -1.0, 0.0])
    y = np.array([0.0, 1.0, 0.0, -1.0])
    np.testing.assert_allclose(_scaled_angles(x, y), [0.0, 0.25, 0.5, 0.75])


def test_scaled_angles_range():
    rng = np.random.default_rng(0)
    a = _scaled_angles(rng.normal(size=1000), rng.normal(size=1000))
    assert np.all((a >= 0) & (a < 1))


@pytest.mark.parametrize(
    "x,y,expected",
    [(0.9, 0.1, -0.2), (0.1, 0.9, 0.2), (0.3, 0.3, 0.0), (0.0, 0.5, -0.5)],
)
def test_delta_wraps(x, y, expected):
    assert _delta(x, y) == pytest.approx(expected)


def test_delta_range():
    d = _delta(np.linspace(-3, 3, 1001), 0.0)
    assert np.all((d >= -0.5) & (d < 0.5))


def test_angular_mean_and_spread():
    ang = np.array([0.1, 0.3])
    assert _angular_mean(np.cos(ang), np.sin(ang)) == pytest.approx(0.2)

    same = np.full(5, 1.3)
    assert _angular_spread(np.cos(same), np.sin(same)) == pytest.approx(0.0, abs=1e-12)
    opposite = np.array([0.0, np.pi])
    assert _angular_spread(np.cos(opposite), np.sin(opposite)) == pytest.approx(2.0)


def test_fischer_circ_corr():
    phi = np.random.default_rng(4).uniform(0.0, 0.6, size=40)
    assert _fischer_circ_corr(phi, phi) == pytest.approx(1.0)
    assert _fischer_circ_corr(phi, -phi) == pytest.approx(-1.0)
    assert _fischer_circ_corr(phi, phi + 0.37) == pytest.approx(1.0)  # rotation
    assert _fischer_circ_corr(phi, phi + 2.0) == pytest.approx(1.0)  # whole cycles


def _fake_runs(monkeypatch, specs):
    """Patch sparse_cyclic_pca in COFE.analyse to return predefined runs."""
    runs = iter(
        SimpleNamespace(uns={"scpca": {"converged": c, "rss": r}}, tag=i)
        for i, (c, r) in enumerate(specs)
    )
    monkeypatch.setattr(analyse, "sparse_cyclic_pca", lambda **kw: next(runs))


def _call_multi_start(n):
    dummy = SimpleNamespace(copy=lambda: None)
    return _multi_start(
        adata=dummy,
        s=None,
        scale_by_features=False,
        restarts=n,
        tol=1e-3,
        tol_z=1e-6,
        max_iter=10,
        ncores=None,
        seed=0,
    )


def test_multi_start_picks_lowest_rss(monkeypatch):
    _fake_runs(monkeypatch, [(True, 3.0), (True, 1.0), (True, 2.0)])
    assert _call_multi_start(3).tag == 1


def test_multi_start_warns_when_none_converged(monkeypatch):
    _fake_runs(monkeypatch, [(False, 3.0), (False, 1.0), (False, 2.0)])
    with pytest.warns(UserWarning, match="None of the restarts converged"):
        best = _call_multi_start(3)
    assert best.tag == 1


def test_multi_start_real_run(prep_adata):
    out = _multi_start(
        adata=prep_adata,
        s=2.0,
        scale_by_features=False,
        restarts=3,
        tol=1e-4,
        tol_z=1e-6,
        max_iter=300,
        ncores=None,
        seed=0,
    )
    assert out.uns["scpca"]["converged"]


def test_calculate_cv_builds_mask_from_indices(monkeypatch, prep_adata):
    captured = {}

    def fake_masked(adata, mask, **kw):
        captured["mask"] = mask
        captured["kw"] = kw
        return adata

    monkeypatch.setattr(analyse, "sparse_cyclic_pca_masked", fake_masked)
    cv_ind = _shuffled_checkerboard(prep_adata.shape, 4, 1, seed=0)[0]
    _calculate_cv(
        prep_adata,
        s=2.0,
        tol=1e-3,
        tol_z=1e-6,
        max_iter=50,
        cv_ind=cv_ind,
        scale_by_features=False,
        seed=3,
    )

    mask = captured["mask"]
    assert mask.shape == prep_adata.shape
    assert mask.sum() == len(cv_ind)
    assert mask.ravel()[cv_ind].all()
    assert captured["kw"]["s"] == 2.0 and captured["kw"]["seed"] == 3


def test_calculate_cv_real_run(prep_adata):
    cv_ind = _shuffled_checkerboard(prep_adata.shape, 5, 1, seed=0)[0]
    out = _calculate_cv(
        prep_adata.copy(),
        s=2.5,
        tol=1e-3,
        tol_z=1e-6,
        max_iter=400,
        cv_ind=cv_ind,
        scale_by_features=False,
        seed=0,
    )
    assert np.isfinite(out.uns["scpca"]["cv_err"])
