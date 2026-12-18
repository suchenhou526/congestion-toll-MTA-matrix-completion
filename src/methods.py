"""Matrix-completion methods and baselines.

Every method takes Y (N x T array; any value where unobserved) and a boolean mask `obs` (True = cell may be used
for fitting) and returns a completed N x T matrix.

Model for the three low-rank methods (as in MC-NNM, Athey et al. 2021):
    Y_it = a_i + b_t + L_it + noise,   L low-rank
a_i (row level) and b_t (column level) are unpenalized fixed effects; only L is truncated / shrunk / factorized.
Without them, nuclear-norm shrinkage pulls the hidden block toward zero (see README)."""
import numpy as np


GROUPS = None  # optional column groups (the 8 bands): row fixed effects then differ by band


def _fixed_effects(R, obs, iters=20):
    """Fixed effects fitted on observed cells of R: a row level (per band if GROUPS is set) + a column level.
    Returns a (N x T matrix of row levels) and b (T vector)."""
    N, T = R.shape
    g = np.zeros(T, int) if GROUPS is None else GROUPS
    G = g.max() + 1; onehot = np.eye(G)[g]                      # T x G
    W = obs.astype(float); b = np.zeros(T)
    for _ in range(iters):
        num = (W * (R - b[None, :])) @ onehot; den = W @ onehot
        A = num / np.maximum(den, 1e-9)                           # N x G
        a = A @ onehot.T                                          # N x T
        b = (W * (R - a)).sum(0) / np.maximum(W.sum(0), 1)
    return a, b


def _impute_loop(Y, obs, step, fe=True, iters=3000, tol=1e-7, L0=None):
    """Generic impute loop: Z = observed values with missing cells filled by the current fit; `step` maps the
    residual matrix to its low-rank part. Starts from the two-way fixed-effects fit."""
    a, b = _fixed_effects(Y, obs) if fe else (np.zeros(Y.shape), np.zeros(Y.shape[1]))
    L = np.zeros_like(Y) if L0 is None else L0
    prev = None
    for _ in range(iters):
        Z = np.where(obs, Y, a + b[None, :] + L)
        if not np.isfinite(Z).all():          # diverged (e.g. hard-impute at high k): report failure
            nanfit = np.full(Y.shape, np.nan)
            return nanfit, np.zeros_like(Y)
        if fe:
            a, b = _fixed_effects(Z - L, np.ones_like(obs))
        try:
            L = step(Z - a - b[None, :])
        except np.linalg.LinAlgError:         # numerically diverged: report failure
            return np.full(Y.shape, np.nan), np.zeros_like(Y)
        fit = a + b[None, :] + L
        if prev is not None and np.linalg.norm((fit - prev)[~obs]) <= tol * max(np.linalg.norm(prev[~obs]), 1e-12):
            break
        prev = fit
    return fit, L


def hard_impute(Y, obs, k, fe=True, return_state=False, **kw):
    """Iterative truncated SVD: keep the top k singular values."""
    def step(R):
        U, s, Vt = np.linalg.svd(R, full_matrices=False)
        return (U[:, :k] * s[:k]) @ Vt[:k]
    fit, L = _impute_loop(Y, obs, step, fe=fe, **kw)
    return (fit, L) if return_state else fit


def soft_impute_path(Y, obs, lambdas, fe=True, L0=None, return_state=False, **kw):
    """Soft-impute / MC-NNM: shrink every singular value by lambda (decreasing grid, warm starts). {lambda: fit}."""
    out, L = {}, L0
    for lam in sorted(lambdas, reverse=True):
        def step(R, lam=lam):
            U, s, Vt = np.linalg.svd(R, full_matrices=False)
            return (U * np.maximum(s - lam, 0)) @ Vt
        fit, L = _impute_loop(Y, obs, step, fe=fe, L0=L, **kw)
        out[lam] = fit
    return (out, L) if return_state else out


def als(Y, obs, k, lam, fe=True, seed=0, iters=500, tol=1e-6, UV0=None, return_state=False):
    """Matrix factorization L = U V^T by alternating ridge regressions on observed cells only."""
    rng = np.random.default_rng(seed)
    N, T = Y.shape
    W = obs.astype(float)
    a, b = _fixed_effects(Y, obs) if fe else (np.zeros((N, T)), np.zeros(T))
    U = rng.normal(scale=0.1, size=(N, k)); V = rng.normal(scale=0.1, size=(T, k))
    if UV0 is not None:
        U, V = UV0[0].copy(), UV0[1].copy()
    I = lam * np.eye(k); prev = np.inf
    for _ in range(iters):
        R = np.where(obs, Y - a - b[None, :], 0.0)
        G = np.einsum("it,tk,tl->ikl", W, V, V) + I           # one ridge regression per row
        U = np.linalg.solve(G, (R @ V)[..., None])[..., 0]
        G = np.einsum("it,ik,il->tkl", W, U, U) + I           # one ridge regression per column
        V = np.linalg.solve(G, (R.T @ U)[..., None])[..., 0]
        if fe:
            a, b = _fixed_effects(np.where(obs, Y - U @ V.T, 0.0), obs, iters=5)
        resid = W * (Y - a - b[None, :] - U @ V.T)
        loss = (resid ** 2).sum() + lam * ((U ** 2).sum() + (V ** 2).sum())
        if prev - loss < tol * prev:
            break
        prev = loss
    fit = a + b[None, :] + U @ V.T
    return (fit, (U, V)) if return_state else fit


def did_baseline(Y, obs, col_year, col_slot, control_rows):
    """Same slot last year, shifted by the control rows' average change in that slot from last year to this year
    (a difference-in-differences prediction)."""
    L = np.full(Y.shape, np.nan)
    key = {(y, s): j for j, (y, s) in enumerate(zip(col_year, col_slot))}
    for j, (y, s) in enumerate(zip(col_year, col_slot)):
        jp = key.get((y - 1, s))
        if jp is None:
            continue
        c = control_rows & obs[:, j] & obs[:, jp]
        L[:, j] = Y[:, jp] + np.mean(Y[c, j] - Y[c, jp])
    return L
