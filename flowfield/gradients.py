"""What the gradient of the velocity looks like at each place, and how the motion and the heat trade there."""
import numpy as np


def invariants(gradient):
    """Q = - tr L^2 / 2 and R = - tr L^3 / 3 of L_ij = d_j u_i in three dimensions, in units of the mean w.w / 4."""
    _L = np.moveaxis(gradient, (0, 1), (-2, -1))
    _LL = _L @ _L
    _w = _L - _L.swapaxes(-1, -2)
    _unit = 0.5 * (_w**2).sum((-1, -2)).mean() / 4
    return -0.5 * np.trace(_LL, axis1=-2, axis2=-1) / _unit, -np.einsum("...ij,...ji->...", _LL, _L) / 3 / _unit**1.5


def summary(gradient):
    """Shares of the places by the signs of Q and R, the skewness of d_i u_i, and how the vorticity lies on the middle axis
    of the strain (mean square of the cosine; 1/3 if it did not care)."""
    _Q, _R = invariants(gradient)
    _d = np.stack([gradient[_i, _i] for _i in range(3)])
    _L = np.moveaxis(gradient, (0, 1), (-2, -1))
    _axes = np.linalg.eigh(0.5 * (_L + _L.swapaxes(-1, -2)))[1][..., 1]
    _w = np.stack([_L[..., 2, 1] - _L[..., 1, 2], _L[..., 0, 2] - _L[..., 2, 0], _L[..., 1, 0] - _L[..., 0, 1]], -1)
    return {"stretched vortices (Q>0, R<0)": float(((_Q > 0) & (_R < 0)).mean()), "strained sheets (Q<0, R>0)": float(((_Q < 0) & (_R > 0)).mean()),
            "Q>0, R>0": float(((_Q > 0) & (_R > 0)).mean()), "Q<0, R<0": float(((_Q < 0) & (_R < 0)).mean()),
            "skewness": float((_d**3).mean() / (_d**2).mean() ** 1.5),
            "vorticity on the middle axis": float(((_axes * _w).sum(-1) ** 2 / (_w**2).sum(-1)).mean())}


def trade(gradient, theta):
    """How the motion and the heat trade: - Theta : grad u at each place, above 0 where the motion gives to the heat.

    A viscosity ties the out-of-round part of Theta to the strain, so that it can only give; `tied` is the cosine between the
    two as matrices (1 for a viscosity), `returned` what the heat gives back for each unit it is given,
    `uneven` how much the heat differs from place to place (standard deviation / mean)."""
    _d = len(gradient)
    _S = 0.5 * (gradient + gradient.swapaxes(0, 1))
    _out = theta - np.eye(_d)[(...,) + (None,) * _d] * np.einsum("ii...->...", theta) / _d
    _given = -(_out * _S).sum((0, 1))
    _warm = np.einsum("ii...->...", theta) / _d
    _back = -np.minimum(_given, 0).sum() / np.maximum(_given, 0).sum()
    return {"tied": float((_given / np.sqrt((_out**2).sum((0, 1)) * (_S**2).sum((0, 1)))).mean()),
            "places that take back": float((_given < 0).mean()), "returned": float(_back),
            "uneven": float(_warm.std() / _warm.mean())}
