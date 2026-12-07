"""
Spectrum-to-spectrum similarity.

:mod:`~spxtacular.scoring` answers "how well does this *peptide* explain this
spectrum". These functions answer "how alike are these two *spectra*", which is
what spectral library search, replicate comparison and clustering are built on.

    cosine(query, reference, tolerance=20)                  # 0-1
    modified_cosine(query, reference)                       # tolerates a mass shift
    entropy_similarity(query, reference)                    # unweighted entropy

All three align peaks within a tolerance, **one-to-one**: a peak may back at most
one match. Greedy alignment by descending contribution is the convention here
(and what GNPS uses) -- taking every pair within tolerance instead would let one
intense peak match several and inflate the score above 1.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from tacular.types import ToleranceUnit

from .core import Spectrum
from .enums import DEFAULT_FRAGMENT_TOLERANCE, DEFAULT_FRAGMENT_TOLERANCE_UNIT, check_tolerance_unit
from .errors import SpxtacularError

IntensityTransform = Literal["sqrt", "linear", "log"]


def _prepared(
    spectrum: Spectrum,
    transform: IntensityTransform,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """m/z ascending plus transformed, L2-normalised intensities."""
    mz = np.asarray(spectrum.mz, dtype=np.float64)
    inten = np.asarray(spectrum.intensity, dtype=np.float64)

    if mz.size > 1 and bool(np.any(mz[1:] < mz[:-1])):
        order = np.argsort(mz, kind="stable")
        mz, inten = mz[order], inten[order]

    inten = np.clip(inten, 0.0, None)
    if transform == "sqrt":
        # The convention for spectral matching: square-rooting compresses the
        # dynamic range so a single dominant peak cannot carry the whole score.
        inten = np.sqrt(inten)
    elif transform == "log":
        inten = np.log1p(inten)
    elif transform != "linear":
        raise SpxtacularError(f"transform must be 'sqrt', 'linear' or 'log', got {transform!r}")

    norm = float(np.linalg.norm(inten))
    if norm > 0:
        inten = inten / norm
    return mz, inten


def _tolerance_da(target: NDArray[np.float64], tolerance: float, tol_unit: ToleranceUnit) -> NDArray[np.float64]:
    if tol_unit == "ppm":
        return target * tolerance / 1e6
    return np.full_like(target, tolerance)


def _greedy_align(
    mz_a: NDArray[np.float64],
    int_a: NDArray[np.float64],
    mz_b: NDArray[np.float64],
    int_b: NDArray[np.float64],
    tolerance: float,
    tol_unit: ToleranceUnit,
    shifts: tuple[float, ...] = (0.0,),
) -> list[tuple[int, int]]:
    """Pair peaks one-to-one, strongest contribution first.

    ``shifts`` lists the m/z offsets to consider; ``(0.0,)`` is a plain cosine,
    and adding a precursor mass difference is what makes the modified cosine
    tolerate a modification.
    """
    pairs: list[tuple[float, int, int]] = []
    for shift in shifts:
        target = mz_a + shift
        tol = _tolerance_da(np.abs(target), tolerance, tol_unit)
        lo = np.searchsorted(mz_b, target - tol, side="left")
        hi = np.searchsorted(mz_b, target + tol, side="right")
        for i in range(mz_a.size):
            for j in range(int(lo[i]), int(hi[i])):
                pairs.append((int_a[i] * int_b[j], i, j))

    pairs.sort(key=lambda t: t[0], reverse=True)

    used_a: set[int] = set()
    used_b: set[int] = set()
    matched: list[tuple[int, int]] = []
    for _, i, j in pairs:
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        matched.append((i, j))
    return matched


def cosine(
    query: Spectrum,
    reference: Spectrum,
    *,
    tolerance: float = DEFAULT_FRAGMENT_TOLERANCE,
    tolerance_unit: ToleranceUnit = DEFAULT_FRAGMENT_TOLERANCE_UNIT,
    transform: IntensityTransform = "sqrt",
) -> float:
    """Cosine similarity between two spectra, 0 to 1.

    The standard spectral dot product: intensities are square-rooted by default,
    each spectrum is normalised to unit length, and peaks are matched one-to-one
    within ``tolerance``. The score is the sum of the matched products, so it is
    1.0 only when every peak pairs up with the same relative intensity, and
    unaffected by an overall scaling of either spectrum.

    Parameters
    ----------
    query, reference:
        Spectra to compare. Any m/z order is accepted.
    tolerance, tolerance_unit:
        Peak matching window, ``"da"`` (default) or ``"ppm"``.
    transform:
        ``"sqrt"`` (default, the matching convention), ``"linear"`` or ``"log"``.

    Returns
    -------
    float in ``[0, 1]``. Returns ``0.0`` if either spectrum is empty or has no
    positive intensity.
    """
    tol_unit = check_tolerance_unit(tolerance_unit)
    mz_a, int_a = _prepared(query, transform)
    mz_b, int_b = _prepared(reference, transform)
    if mz_a.size == 0 or mz_b.size == 0 or int_a.sum() == 0 or int_b.sum() == 0:
        return 0.0

    total = sum(int_a[i] * int_b[j] for i, j in _greedy_align(mz_a, int_a, mz_b, int_b, tolerance, tol_unit))
    # Both vectors are unit-length, so Cauchy-Schwarz bounds this at 1; clamp
    # only to absorb floating-point drift.
    return float(min(1.0, max(0.0, total)))


def _precursor_mz_of(spectrum: Spectrum, side: str) -> float:
    """Return the m/z of ``spectrum``'s first precursor, for :func:`modified_cosine`.

    ``side`` names the argument (``"query"``, ``"reference"``) in the error raised
    when the spectrum carries no precursor: a plain :class:`~spxtacular.core.Spectrum`,
    or an :class:`~spxtacular.core.MsnSpectrum` whose ``precursors`` is empty.
    """
    precursors = getattr(spectrum, "precursors", None) or []
    if not precursors:
        raise SpxtacularError(
            f"modified_cosine needs a precursor m/z for the {side} spectrum, which has no precursor: "
            f"pass {side}_precursor_mz, or give the spectrum a precursor"
        )
    return float(precursors[0].precursor_mz)


def modified_cosine(
    query: Spectrum,
    reference: Spectrum,
    query_precursor_mz: float | None = None,
    reference_precursor_mz: float | None = None,
    *,
    tolerance: float = DEFAULT_FRAGMENT_TOLERANCE,
    tolerance_unit: ToleranceUnit = DEFAULT_FRAGMENT_TOLERANCE_UNIT,
    transform: IntensityTransform = "sqrt",
) -> float:
    """Cosine that also matches peaks displaced by the precursor mass difference.

    Two spectra of the same molecule differing by one modification share many
    fragments, but every fragment containing the modified site is shifted by the
    modification's mass. A plain cosine sees those as mismatches and scores the
    pair as unrelated; allowing the precursor difference as a second alignment
    offset recovers them. This is the GNPS molecular-networking metric.

    Parameters
    ----------
    query, reference:
        Spectra to compare.
    query_precursor_mz, reference_precursor_mz:
        Precursor m/z of each. Their difference is the extra offset considered.
        When omitted (``None``), the m/z of the spectrum's first precursor is
        used, as on an :class:`~spxtacular.core.MsnSpectrum` read from a file;
        a value given here overrides the spectrum's own.
    tolerance, tolerance_unit, transform:
        As for :func:`cosine`.

    Returns
    -------
    float in ``[0, 1]``. Equals :func:`cosine` when the precursors match.

    Raises
    ------
    SpxtacularError
        If a precursor m/z is omitted and that spectrum has no precursor.
    """
    query_mz = _precursor_mz_of(query, "query") if query_precursor_mz is None else float(query_precursor_mz)
    reference_mz = (
        _precursor_mz_of(reference, "reference") if reference_precursor_mz is None else float(reference_precursor_mz)
    )
    tol_unit = check_tolerance_unit(tolerance_unit)
    mz_a, int_a = _prepared(query, transform)
    mz_b, int_b = _prepared(reference, transform)
    if mz_a.size == 0 or mz_b.size == 0 or int_a.sum() == 0 or int_b.sum() == 0:
        return 0.0

    shift = reference_mz - query_mz
    shifts = (0.0,) if shift == 0.0 else (0.0, shift)

    total = sum(int_a[i] * int_b[j] for i, j in _greedy_align(mz_a, int_a, mz_b, int_b, tolerance, tol_unit, shifts))
    return float(min(1.0, max(0.0, total)))


def _spectral_entropy(intensity: NDArray[np.float64]) -> float:
    """Shannon entropy of an intensity vector normalised to a probability."""
    total = float(intensity.sum())
    if total <= 0:
        return 0.0
    p = intensity / total
    p = p[p > 0]
    return float(-np.sum(p * np.log(p)))


def _entropy_weights(p: NDArray[np.float64]) -> NDArray[np.float64]:
    """Entropy-dependent weights of Li et al. (2021), applied to a probability vector.

    Below a natural-log Shannon entropy of 3, each intensity is raised to
    ``w = 0.25 + 0.25 * S`` and the result renormalized to sum 1; at or above 3 the
    vector is returned unchanged, so a flat 40-peak spectrum (S = ln 40) is its own weight.
    """
    s = _spectral_entropy(p)
    if s < 3.0:
        w = p ** (0.25 + 0.25 * s)
        return w / w.sum()
    return p


def entropy_similarity(
    query: Spectrum,
    reference: Spectrum,
    *,
    tolerance: float = DEFAULT_FRAGMENT_TOLERANCE,
    tolerance_unit: ToleranceUnit = DEFAULT_FRAGMENT_TOLERANCE_UNIT,
    weighted: bool = False,
) -> float:
    """Entropy similarity between two spectra, from 0 to 1.

    Compare the entropy of the merged distribution with the original entropies.
    Intensities are clipped to nonnegative values and probability-normalized.
    Peaks are greedily aligned one-to-one. No noise removal, precursor removal,
    or additional centroiding is applied; preprocess inputs consistently before
    comparing scores.

    ``weighted=False`` (the default) is the unweighted variant. ``weighted=True``
    scores the entropy-weighted variant the method was introduced with (Li, Y.,
    Kind, T., Folz, J. et al., "Spectral entropy outperforms MS/MS dot product
    similarity for small-molecule compound identification", *Nature Methods* 18,
    1524-1531, 2021, https://doi.org/10.1038/s41592-021-01331-z): when a
    spectrum's natural-log Shannon entropy is below 3, its normalized
    intensities are each raised to ``w = 0.25 + 0.25 * S`` and renormalized to
    sum 1; at or above 3 they are left unchanged.

    Returns
    -------
    float in ``[0, 1]``; ``0.0`` if either spectrum is empty.
    """
    tol_unit = check_tolerance_unit(tolerance_unit)
    # Entropy is defined on the raw intensity distribution, so no sqrt here.
    mz_a, int_a = _prepared(query, "linear")
    mz_b, int_b = _prepared(reference, "linear")
    if mz_a.size == 0 or mz_b.size == 0 or int_a.sum() == 0 or int_b.sum() == 0:
        return 0.0

    a = int_a / int_a.sum()
    b = int_b / int_b.sum()

    if weighted:
        # The entropy-weighted variant weights each spectrum before alignment.
        a = _entropy_weights(a)
        b = _entropy_weights(b)

    matched = _greedy_align(mz_a, a, mz_b, b, tolerance, tol_unit)
    pair_a = {i for i, _ in matched}
    pair_b = {j for _, j in matched}

    # Merged distribution: matched peaks add, unmatched carry their own weight.
    merged = [a[i] + b[j] for i, j in matched]
    merged += [a[i] for i in range(a.size) if i not in pair_a]
    merged += [b[j] for j in range(b.size) if j not in pair_b]
    merged_arr = np.asarray(merged, dtype=np.float64)

    s_a, s_b = _spectral_entropy(a), _spectral_entropy(b)
    s_ab = _spectral_entropy(merged_arr / 2.0)

    # 1 - (2*S_ab - S_a - S_b) / ln(4); the normaliser puts the result in [0, 1].
    similarity = 1.0 - (2.0 * s_ab - s_a - s_b) / math.log(4)
    return float(min(1.0, max(0.0, similarity)))
