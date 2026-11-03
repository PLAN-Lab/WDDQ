import numpy as np
import tqdm


def polynomial_mmd2(
    feats1: np.ndarray,
    feats2: np.ndarray,
    n_subsets: int | None = None,
    subset_size: int = 1000,
    gamma: float | None = None,
    coef0: float = 1.0,
    degree: int = 3,
    seed: int = 0,
    verbose: bool = False,
):
    m = min(feats1.shape[0], feats2.shape[0])
    m = min(m, subset_size)
    if n_subsets is None:
        n_subsets = 100 if (m < feats1.shape[0] or m < feats2.shape[0]) else 1
    mmds = np.zeros(n_subsets)

    rng = np.random.default_rng(seed)
    gamma = 1.0 / feats1.shape[1] if gamma is None else gamma
    it = tqdm.trange(n_subsets, desc="MMD") if verbose else range(n_subsets)
    for i in it:
        x = feats1[rng.choice(len(feats1), m, replace=True)]
        y = feats2[rng.choice(len(feats2), m, replace=True)]
        k_xx = (gamma * (x @ x.T) + coef0) ** degree
        k_yy = (gamma * (y @ y.T) + coef0) ** degree
        k_xy = (gamma * (x @ y.T) + coef0) ** degree

        diag_x = np.diagonal(k_xx)
        diag_y = np.diagonal(k_yy)
        # Sum over j != i
        kt_xx_sums = k_xx.sum(axis=1) - diag_x
        kt_yy_sums = k_yy.sum(axis=1) - diag_y
        # Unbiased estimator
        mmd2 = (kt_xx_sums.sum() + kt_yy_sums.sum()) / (m * (m - 1))
        mmd2 -= 2 * k_xy.sum() / (m * m)

        mmds[i] = mmd2
        if isinstance(it, tqdm.tqdm):
            it.set_postfix({"mean": mmds[: i + 1].mean()})

    return mmds
