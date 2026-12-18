from dataclasses import dataclass
from typing import overload
import numpy as np
import scipy.stats
from plum import dispatch
from sklearn.metrics import mutual_info_score
from sklearn.preprocessing import KBinsDiscretizer


@dataclass(frozen=True)
class Metric: ...


@dataclass(frozen=True)
class MutualInformationGap(Metric):
    bins: int


@dataclass(frozen=True)
class Modularity(Metric):
    bins: int


@dataclass(frozen=True)
class GaussianTotalCorrelation(Metric): ...


def binned(values: np.ndarray, bins: int) -> np.ndarray:
    discretizer = KBinsDiscretizer(n_bins=bins, encode="ordinal", strategy="uniform")
    return discretizer.fit_transform(values).astype(np.int64)


def information_matrix(latent_means: np.ndarray, factors: np.ndarray, bins: int) -> np.ndarray:
    latent_bins = binned(latent_means, bins)
    factor_bins = binned(factors, bins)
    return np.array([[mutual_info_score(latent, factor) for factor in factor_bins.T] for latent in latent_bins.T])


@overload
def score(kind: MutualInformationGap, latent_means: np.ndarray, factors: np.ndarray) -> float:
    information = information_matrix(latent_means, factors, kind.bins)
    factor_entropy = np.array([scipy.stats.entropy(np.bincount(factor)) for factor in binned(factors, kind.bins).T])
    ranked = np.sort(information, axis=0)
    gaps = ranked[-1] - ranked[-2]
    return float(np.mean(gaps / np.where(factor_entropy > 0, factor_entropy, 1.0)))


@overload
def score(kind: Modularity, latent_means: np.ndarray, factors: np.ndarray) -> float:
    information = information_matrix(latent_means, factors, kind.bins)
    factor_count = information.shape[1]
    if factor_count < 2:
        return float("nan")
    largest = information.max(axis=1)
    off_target = (information**2).sum(axis=1) - largest**2
    deviation = off_target / (np.where(largest > 0, largest**2, 1.0) * (factor_count - 1))
    return float(np.mean(1.0 - deviation))


@overload
def score(kind: GaussianTotalCorrelation, latent_means: np.ndarray, factors: np.ndarray) -> float:
    if latent_means.shape[1] < 2:
        return float("nan")
    covariance = np.cov(latent_means.T)
    variances = np.diag(covariance)
    sign, log_determinant = np.linalg.slogdet(covariance)
    if sign <= 0 or np.any(variances <= 0):
        return float("nan")
    return float(0.5 * (np.log(variances).sum() - log_determinant))


@overload
def score(kind: Metric, latent_means: np.ndarray, factors: np.ndarray) -> float:
    raise TypeError(f"no score for {type(kind).__name__}")


@dispatch
def score(kind: Metric, latent_means: np.ndarray, factors: np.ndarray) -> float:
    raise TypeError(f"no score for {type(kind).__name__}")
