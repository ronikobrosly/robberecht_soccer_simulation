"""The Bayesian in-game win probability model (paper sections 3.1 and 3.3).

Future goals after frame t are modelled as independent Poissons,

    y_{>t,home} ~ Pois((T - t) * theta_{t,home})
    y_{>t,away} ~ Pois((T - t) * theta_{t,away})

with scoring intensities driven by the game-state features,

    theta_{t,home} = invlogit(a_t . x_{t,home} + beta + Ha)
    theta_{t,away} = invlogit(a_t . x_{t,away} + beta)

where the time-varying coefficients a_t follow a Gaussian random walk over
the T=100 frames (a_0 ~ N(0,2), a_t ~ N(a_{t-1}, 2)) and beta, Ha ~ N(0,2),
variances as in the paper. Trained with PyMC3's ADVI; predictions average
the win/draw/loss probabilities over posterior samples (the paper uses
2,000 posterior predictive samples).
"""
import numpy as np
from scipy import stats
from scipy.special import expit

from . import FULL_FEATURES, T_FRAMES


def fit_advi(X, y, t, is_home, n_iter=150000, n_samples=2000, seed=42,
             minibatch=None, progressbar=True):
    """Fit with ADVI; returns (posterior dict, ELBO history).

    With `minibatch`, rows are subsampled per iteration (paper App. A trains
    on "batched" data with mini-batches); the likelihood is rescaled via
    total_size. Row fields are packed into one array so a single Minibatch
    keeps X, y, t and is_home aligned within each draw.
    """
    import pymc3 as pm
    import theano.tensor as tt

    N, F = X.shape
    with pm.Model():
        a = pm.GaussianRandomWalk(
            "a", sigma=np.sqrt(2.0), shape=(T_FRAMES, F),
            init=pm.Normal.dist(0.0, np.sqrt(2.0)),
            testval=np.zeros((T_FRAMES, F)),
        )
        beta = pm.Normal("beta", 0.0, np.sqrt(2.0), testval=-4.0)
        ha = pm.Normal("ha", 0.0, np.sqrt(2.0))
        if minibatch and minibatch < N:
            D = pm.Minibatch(np.column_stack([X, y, t, is_home]),
                             batch_size=minibatch)
            Xb, yb = D[:, :F], D[:, F]
            tb = tt.cast(D[:, F + 1], "int64")
            hb = D[:, F + 2]
            eta = tt.sum(a[tb - 1] * Xb, axis=1) + beta + ha * hb
            pm.Poisson("goals", mu=(T_FRAMES - tb) * pm.math.invlogit(eta),
                       observed=yb, total_size=N)
        else:
            eta = tt.sum(a[t - 1] * X, axis=1) + beta + ha * is_home
            pm.Poisson("goals", mu=(T_FRAMES - t) * pm.math.invlogit(eta),
                       observed=y)
        approx = pm.fit(n=n_iter, method="advi", progressbar=progressbar,
                        random_seed=seed)
        trace = approx.sample(n_samples)
    posterior = {"a": trace["a"], "beta": trace["beta"], "ha": trace["ha"]}
    return posterior, np.asarray(approx.hist)


class WinProbModel:
    """Posterior win/draw/loss predictions from saved ADVI samples."""

    def __init__(self, a, beta, ha, features):
        self.a = a          # (S, T, F)
        self.beta = beta    # (S,)
        self.ha = ha        # (S,)
        self.features = list(features)

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=False)
        return cls(z["a"], z["beta"], z["ha"], [str(f) for f in z["features"]])

    def save(self, path):
        np.savez_compressed(path, a=self.a.astype(np.float32),
                            beta=self.beta, ha=self.ha,
                            features=np.array(self.features))

    def _lambda(self, x_t, t, home, neutral):
        """Posterior samples of the expected remaining goals (T - t) * theta."""
        eta = self.a[:, t - 1, :] @ x_t + self.beta
        if home and not neutral:
            eta = eta + self.ha
        return (T_FRAMES - t) * expit(eta)

    def predict_match(self, Xh, Xa, neutral=True):
        """Win/draw/loss probabilities (home perspective) for frames 1..T.

        Xh, Xa: (T, F) per-frame feature matrices in self.features order.
        """
        d_col = self.features.index("score_diff")
        probs = np.zeros((T_FRAMES, 3))
        for t in range(1, T_FRAMES):
            lam_h = np.maximum(self._lambda(Xh[t - 1], t, True, neutral), 1e-10)
            lam_a = np.maximum(self._lambda(Xa[t - 1], t, False, neutral), 1e-10)
            k = -int(round(Xh[t - 1, d_col]))  # home wins iff future diff > k
            win = float(np.mean(1.0 - stats.skellam.cdf(k, lam_h, lam_a)))
            draw = float(np.mean(stats.skellam.pmf(k, lam_h, lam_a)))
            probs[t - 1] = (win, draw, max(0.0, 1.0 - win - draw))
        final_d = Xh[-1, d_col]
        probs[-1] = ((final_d > 0) * 1.0, (final_d == 0) * 1.0, (final_d < 0) * 1.0)
        return probs

    def coefficient_summary(self):
        """Mean and sd of each feature's time-varying weight (paper Fig. 5)."""
        return self.a.mean(axis=0), self.a.std(axis=0)


def ranked_probability_score(probs, outcome):
    """RPS (paper eq. 3). probs: (N,3) win/draw/loss; outcome: 0, 1 or 2."""
    e = np.zeros(3)
    e[outcome] = 1.0
    cp = np.cumsum(probs, axis=1)
    ce = np.cumsum(e)
    return 0.5 * ((cp - ce) ** 2).sum(axis=1)


def expected_calibration_error(pred, actual, bins=5):
    """Multi-class ECE (paper eq. 2) over the most-likely-outcome probability."""
    pred = np.asarray(pred)
    conf = pred.max(axis=1)
    hit = (pred.argmax(axis=1) == np.asarray(actual)).astype(float)
    edges = np.linspace(conf.min(), conf.max() + 1e-9, bins + 1)
    ece, n = 0.0, len(conf)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf >= lo) & (conf < hi)
        if m.any():
            ece += (m.sum() / n) * abs(hit[m].mean() - conf[m].mean())
    return ece
