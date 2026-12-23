"""Tests for COFE.scpca: thresholding and (masked) sparse cyclic PCA."""

import numpy as np
import pytest
from scipy.linalg import norm

from COFE.analyse import _angular_mean, _delta, _fischer_circ_corr, _scaled_angles
from COFE.scpca import (
    _opt_thresh,
    _soft_thresh,
    sparse_cyclic_pca,
    sparse_cyclic_pca_masked,
)

# ---------------------------------------------------------------------------
# _soft_thresh
# ---------------------------------------------------------------------------


def test_soft_thresh_shrinks_and_keeps_sign():
    x = np.array([3.0, -2.0, 0.5, -0.25, 0.0])
    out = _soft_thresh(x, 1.0)
    np.testing.assert_allclose(out, [2.0, -1.0, 0.0, 0.0, 0.0])


def test_soft_thresh_zero_limit_is_identity():
    x = np.array([[1.5], [-0.3], [0.0]])
    np.testing.assert_array_equal(_soft_thresh(x, 0.0), x)


def test_soft_thresh_negative_limit_raises():
    with pytest.raises(ValueError):
        _soft_thresh(np.array([1.0, 2.0]), -0.1)


# ---------------------------------------------------------------------------
# _opt_thresh
# ---------------------------------------------------------------------------


def test_opt_thresh_returns_input_if_constraint_satisfied():
    x = np.zeros((10, 1))
    x[0] = 5.0
    x[1] = 0.1  # l1/l2 ~ 1.02, well below s
    out = _opt_thresh(x, 3.0)
    assert out is x


@pytest.mark.parametrize("p", [50, 100, 500])
@pytest.mark.parametrize("s", [1.5, 2.0, 4.0])
def test_opt_thresh_enforces_l1_constraint(p, s):
    rng = np.random.default_rng(p + int(10 * s))
    x = rng.laplace(size=(p, 1))
    assert norm(x / norm(x), 1) > s  # constraint active

    out = _opt_thresh(x, s)
    out_normed = out / norm(out)

    assert norm(out_normed, 1) <= s + 1e-6
    assert np.count_nonzero(out) < np.count_nonzero(x)


def test_opt_thresh_preserves_sign_and_never_increases_magnitude():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(50, 1))
    out = _opt_thresh(x, 2.0)
    nz = out != 0
    assert np.all(np.sign(out[nz]) == np.sign(x[nz]))
    assert np.all(np.abs(out) <= np.abs(x) + 1e-12)


# ---------------------------------------------------------------------------
# sparse_cyclic_pca
# ---------------------------------------------------------------------------


def test_scpca_output_structure(prep_adata):
    out = sparse_cyclic_pca(prep_adata.copy(), seed=0)
    assert out.obsm["X_scpca"].shape == (out.n_obs, 2)
    assert out.varm["PCs"].shape == (out.n_vars, 2)
    assert set(out.uns["scpca"]) == {"d", "converged", "rss", "score"}


def test_scpca_components_on_unit_circle(prep_adata):
    out = sparse_cyclic_pca(prep_adata.copy(), seed=0)
    radii = np.linalg.norm(out.obsm["X_scpca"], axis=1)
    np.testing.assert_allclose(radii, 1.0, atol=1e-10)


def test_scpca_loadings_unit_norm(prep_adata):
    out = sparse_cyclic_pca(prep_adata.copy(), s=2.0, seed=0)
    np.testing.assert_allclose(np.linalg.norm(out.varm["PCs"], axis=0), 1.0, atol=1e-10)


def test_scpca_converges_and_rss_bounded(prep_adata):
    out = sparse_cyclic_pca(prep_adata.copy(), seed=0)
    assert out.uns["scpca"]["converged"]
    assert 0.0 <= out.uns["scpca"]["rss"] <= norm(prep_adata.X, "fro") ** 2
    assert out.uns["scpca"]["d"] > 0


def test_scpca_reproducible_with_seed(prep_adata):
    a = sparse_cyclic_pca(prep_adata.copy(), s=2.5, seed=42)
    b = sparse_cyclic_pca(prep_adata.copy(), s=2.5, seed=42)
    np.testing.assert_array_equal(a.obsm["X_scpca"], b.obsm["X_scpca"])
    np.testing.assert_array_equal(a.varm["PCs"], b.varm["PCs"])
    assert a.uns["scpca"] == b.uns["scpca"]


def test_scpca_different_seeds_both_valid(prep_adata):
    for seed in (1, 2):
        out = sparse_cyclic_pca(prep_adata.copy(), seed=seed)
        np.testing.assert_allclose(
            np.linalg.norm(out.obsm["X_scpca"], axis=1), 1.0, atol=1e-10
        )
        assert out.uns["scpca"]["converged"]


def test_scpca_sparse_vs_dense(prep_adata):
    s = 2.0
    sparse = sparse_cyclic_pca(prep_adata.copy(), s=s, seed=0)
    dense = sparse_cyclic_pca(prep_adata.copy(), s=None, seed=0)

    V = sparse.varm["PCs"]
    assert np.any(V == 0)
    assert np.all(np.abs(V).sum(axis=0) <= s + 1e-6)
    assert np.all(dense.varm["PCs"] != 0)


def test_scpca_sparsity_monotone_in_s(prep_adata):
    nnz = []
    for s in (1.2, 2.5, None):
        out = sparse_cyclic_pca(prep_adata.copy(), s=s, seed=0)
        nnz.append(np.count_nonzero(out.varm["PCs"]))
    assert nnz[0] <= nnz[1] <= nnz[2]
    assert nnz[2] == 2 * prep_adata.n_vars


def test_scpca_recovers_circular_ordering(circle_adata):
    out = sparse_cyclic_pca(circle_adata.copy(), seed=0)
    Y = out.obsm["X_scpca"]
    est = _scaled_angles(Y[:, 0], Y[:, 1])
    theta = circle_adata.obs["time"].to_numpy()

    def residual(diff):
        # remove the best constant rotation, then wrap to [-0.5, 0.5)
        diff = _delta(diff, 0.0)
        offset = _angular_mean(np.cos(2 * np.pi * diff), np.sin(2 * np.pi * diff))
        return np.abs(_delta(diff, offset / (2 * np.pi)))

    # Ordering is identifiable only up to rotation and reflection
    err = min(residual(est - theta).max(), residual(est + theta).max())
    assert err < 0.05
    assert abs(_fischer_circ_corr(est, theta)) > 0.9


def test_scpca_scale_by_features_requires_std(prep_adata):
    adata = prep_adata.copy()
    del adata.var["std"]
    with pytest.raises(KeyError):
        sparse_cyclic_pca(adata, scale_by_features=True, seed=0)


def test_scpca_not_converged_with_zero_iterations(prep_adata):
    out = sparse_cyclic_pca(prep_adata.copy(), max_iter=0, seed=0)
    assert not out.uns["scpca"]["converged"]


# ---------------------------------------------------------------------------
# sparse_cyclic_pca_masked
# ---------------------------------------------------------------------------


def _random_mask(shape, frac=0.1, seed=0):
    rng = np.random.default_rng(seed)
    return rng.uniform(size=shape) < frac


def test_masked_output_structure(prep_adata):
    mask = _random_mask(prep_adata.shape)
    out = sparse_cyclic_pca_masked(prep_adata.copy(), mask, s=2.0, seed=0)
    assert out.obsm["X_scpca"].shape == (out.n_obs, 2)
    assert out.varm["PCs"].shape == (out.n_vars, 2)
    assert set(out.uns["scpca"]) == {"d", "converged", "rss", "cv_err"}


def test_masked_empty_mask_matches_unmasked(prep_adata):
    mask = np.zeros(prep_adata.shape, dtype=bool)
    # Run both to tight convergence: the masked variant always performs at
    # least one extra iteration before checking tol_z.
    kw = dict(tol=1e-12, max_iter=5000, seed=7)
    m = sparse_cyclic_pca_masked(prep_adata.copy(), mask, tol_z=1e-9, **kw)
    u = sparse_cyclic_pca(prep_adata.copy(), **kw)

    assert m.uns["scpca"]["converged"]
    assert m.uns["scpca"]["cv_err"] == pytest.approx(0.0, abs=1e-12)
    np.testing.assert_allclose(m.obsm["X_scpca"], u.obsm["X_scpca"], atol=1e-4)
    np.testing.assert_allclose(m.varm["PCs"], u.varm["PCs"], atol=1e-4)
    assert m.uns["scpca"]["rss"] == pytest.approx(u.uns["scpca"]["rss"], rel=1e-3)


def test_masked_cv_err_finite_when_converged(prep_adata):
    mask = _random_mask(prep_adata.shape, frac=0.2, seed=3)
    out = sparse_cyclic_pca_masked(prep_adata.copy(), mask, s=2.5, seed=0)
    assert out.uns["scpca"]["converged"]
    assert np.isfinite(out.uns["scpca"]["cv_err"])
    assert out.uns["scpca"]["cv_err"] >= 0.0


def test_masked_cv_err_nan_when_not_converged(prep_adata):
    mask = _random_mask(prep_adata.shape)
    out = sparse_cyclic_pca_masked(prep_adata.copy(), mask, max_iter=0, seed=0)
    assert not out.uns["scpca"]["converged"]
    assert np.isnan(out.uns["scpca"]["cv_err"])


def test_masked_does_not_modify_input_data(prep_adata):
    adata = prep_adata.copy()
    X_before = adata.X.copy()
    mask = _random_mask(adata.shape, frac=0.2)
    sparse_cyclic_pca_masked(adata, mask, s=2.0, seed=0)
    np.testing.assert_array_equal(adata.X, X_before)
