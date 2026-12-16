"""
Run-level extraction: chromatograms and extracted ion chromatograms.

Everything else in the library works on one spectrum. These functions work on a
*run* -- any iterable of spectra carrying retention times, which is exactly what
``reader.ms1`` yields.

    with spx.Reader("run.d") as reader:
        tic = extract_chromatogram(reader.ms1)
        xics = extract_xic(reader.ms1, [500.2649, 622.0290], tolerance=20)

Two properties shape the design:

**One pass.** A reader is expensive to iterate -- a 65-frame timsTOF run takes
several seconds to load -- and ``reader.ms1`` may be a generator that cannot be
replayed. So every function here consumes the iterable exactly once, and
``extract_xic`` takes a *list* of targets rather than one, so extracting twenty
traces costs one pass rather than twenty.

**Any m/z order.** timsTOF frames are ordered by ion-mobility scan and are only
sorted by m/z *within* each scan, so a ``DReader`` MS1 frame is not globally
sorted. Each frame is sorted once on arrival when needed, after which every
target is a binary search rather than a full scan -- which is what makes many
targets cheap.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import KW_ONLY, dataclass, field
from typing import Any, Literal, Self

import numpy as np
from numpy.typing import NDArray
from tacular.types import ToleranceUnit

from .core import Spectrum
from .enums import check_tolerance_unit
from .errors import SpxtacularError
from .serialization import (
    CHROMATOGRAM_SCHEMA,
    CHROMATOGRAM_SCHEMA_VERSION,
    require_exact_keys,
    require_mapping,
    require_number,
    require_number_array_or_none,
    require_schema,
    require_string,
    strict_json_dumps,
    strict_json_loads,
    to_json_value,
)

Aggregate = Literal["sum", "max"]


@dataclass(frozen=True, slots=True)
class ChromatogramPeak:
    """One integrated peak, with height and area above the selected baseline."""

    apex_rt: float
    start_rt: float
    end_rt: float
    height: float
    area: float
    fwhm: float | None


@dataclass(slots=True)
class Chromatogram:
    """Intensity against retention time.

    Attributes
    ----------
    rt:
        Retention times, seconds, ascending. Extractors use scan indices when
        every input lacks retention time, recording ``meta['rt_unit']='scan_index'``.
    intensity:
        One value per retention time.
    label:
        Short name for the legend, e.g. ``"TIC"`` or ``"m/z 500.2649"``.
    mz:
        Target m/z, for an extracted ion chromatogram. ``None`` for a TIC/BPC.
    tolerance, tolerance_unit:
        The extraction window (``tolerance_unit`` ``"da"`` or ``"ppm"``), kept so a
        figure can say what it plotted.
    """

    rt: NDArray[np.float64]
    intensity: NDArray[np.float64]
    _: KW_ONLY
    label: str = ""
    mz: float | None = None
    tolerance: float | None = None
    tolerance_unit: ToleranceUnit | None = None
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Coerce array inputs and validate the one-row-per-time-point model."""
        self.rt = np.asarray(self.rt, dtype=np.float64)
        self.intensity = np.asarray(self.intensity, dtype=np.float64)
        if self.rt.ndim != 1:
            raise SpxtacularError(f"rt array must be one-dimensional; got shape {self.rt.shape}")
        if self.intensity.ndim != 1:
            raise SpxtacularError(f"intensity array must be one-dimensional; got shape {self.intensity.shape}")
        if len(self.rt) != len(self.intensity):
            raise SpxtacularError(
                "rt and intensity must have the same length; "
                f"intensity has {len(self.intensity)} values, rt has {len(self.rt)}"
            )
        if self.tolerance_unit is not None:
            self.tolerance_unit = check_tolerance_unit(self.tolerance_unit)

    def __len__(self) -> int:
        return len(self.rt)

    def to_dict(self) -> dict[str, Any]:
        """Return a versioned, JSON-compatible representation."""
        return {
            "schema": CHROMATOGRAM_SCHEMA,
            "schema_version": CHROMATOGRAM_SCHEMA_VERSION,
            "kind": "chromatogram",
            "arrays": to_json_value({"rt": self.rt, "intensity": self.intensity}, "arrays"),
            "metadata": to_json_value(
                {
                    "label": self.label,
                    "mz": self.mz,
                    "tolerance": self.tolerance,
                    "tolerance_unit": self.tolerance_unit,
                    "meta": self.meta,
                },
                "metadata",
            ),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> Self:
        """Reconstruct a chromatogram from :meth:`to_dict` output.

        Schema version 1 (spxtacular 0.8) names the unit ``tolerance_type`` and spells
        Da ``"Da"``; it still loads.
        """
        data = require_mapping(payload, "payload")
        require_schema(data, CHROMATOGRAM_SCHEMA, {"chromatogram"}, versions=(1, CHROMATOGRAM_SCHEMA_VERSION))
        unit_key = "tolerance_type" if data["schema_version"] == 1 else "tolerance_unit"

        arrays = require_mapping(data["arrays"], "payload.arrays")
        require_exact_keys(arrays, {"rt", "intensity"}, "payload.arrays")
        rt = require_number_array_or_none(arrays["rt"], "payload.arrays.rt")
        intensity = require_number_array_or_none(arrays["intensity"], "payload.arrays.intensity")
        if rt is None or intensity is None:
            raise SpxtacularError("payload.arrays.rt and payload.arrays.intensity cannot be null")

        metadata = require_mapping(data["metadata"], "payload.metadata")
        require_exact_keys(
            metadata,
            {"label", "mz", "tolerance", unit_key, "meta"},
            "payload.metadata",
        )
        normalized_metadata = to_json_value(metadata, "payload.metadata")
        meta = require_mapping(normalized_metadata["meta"], "payload.metadata.meta")
        unit = require_string(normalized_metadata[unit_key], f"payload.metadata.{unit_key}", nullable=True)
        if unit is not None and data["schema_version"] == 1:
            unit = unit.lower()

        return cls(
            rt=np.asarray(rt, dtype=np.float64),
            intensity=np.asarray(intensity, dtype=np.float64),
            label=require_string(normalized_metadata["label"], "payload.metadata.label"),
            mz=require_number(normalized_metadata["mz"], "payload.metadata.mz", nullable=True),
            tolerance=require_number(normalized_metadata["tolerance"], "payload.metadata.tolerance", nullable=True),
            tolerance_unit=check_tolerance_unit(unit, f"payload.metadata.{unit_key}") if unit is not None else None,
            meta=dict(meta),
        )

    def to_json(self, *, indent: int | None = None) -> str:
        """Encode :meth:`to_dict` output as standards-compliant JSON."""
        return strict_json_dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_json(cls, value: str | bytes | bytearray) -> Self:
        """Reconstruct a chromatogram from a JSON string or UTF-8 byte sequence."""
        payload = require_mapping(strict_json_loads(value), "payload")
        return cls.from_dict(payload)

    @property
    def apex_rt(self) -> float | None:
        """Retention time of the most intense point, or ``None`` if empty."""
        if len(self.rt) == 0:
            return None
        return float(self.rt[int(np.argmax(self.intensity))])

    @property
    def total(self) -> float:
        """Sum of sample intensities, without integration over retention time."""
        return float(self.intensity.sum())

    def integrate(
        self,
        rt_min: float | None = None,
        rt_max: float | None = None,
        *,
        baseline: Literal["none", "linear"] = "linear",
    ) -> ChromatogramPeak | None:
        """Integrate one peak around the most intense sample in the window.

        Parameters
        ----------
        rt_min, rt_max:
            Inclusive limits. On each unspecified side, walk from the apex
            until intensity rises or the trace ends.
        baseline:
            ``"linear"`` subtracts the line through the boundary samples and clips
            negative residuals to zero. ``"none"`` uses the measured intensities.

        Returns
        -------
        ChromatogramPeak or None
            Trapezoidal area is in intensity × seconds, or intensity × scans when
            ``meta["rt_unit"] == "scan_index"``. Full width at half maximum is
            interpolated linearly, or ``None`` if either crossing is missing.
            Returns ``None`` for an empty window or no positive peak above baseline.
        """
        if baseline not in ("none", "linear"):
            raise SpxtacularError(f"baseline must be 'none' or 'linear', got {baseline!r}")
        if any(bound is not None and not np.isfinite(bound) for bound in (rt_min, rt_max)):
            raise SpxtacularError("rt_min and rt_max must be finite")

        start = 0 if rt_min is None else int(np.searchsorted(self.rt, rt_min))
        end = len(self) - 1 if rt_max is None else int(np.searchsorted(self.rt, rt_max, side="right")) - 1
        if start > end:
            return None
        apex = start + int(np.argmax(self.intensity[start : end + 1]))
        if rt_min is None:
            start = apex
            while start > 0 and self.intensity[start - 1] <= self.intensity[start]:
                start -= 1
        if rt_max is None:
            end = apex
            while end + 1 < len(self) and self.intensity[end + 1] <= self.intensity[end]:
                end += 1

        rt = self.rt[start : end + 1]
        y = self.intensity[start : end + 1]
        if baseline == "linear":
            if rt[0] == rt[-1]:
                return None
            y = np.maximum(y - np.interp(rt, [rt[0], rt[-1]], [y[0], y[-1]]), 0.0)
        apex = int(np.argmax(y))
        height = float(y[apex])
        if height <= 0:
            return None
        area = float(np.sum(np.diff(rt) * (y[:-1] + y[1:]) / 2))

        def crossing(step: int) -> float | None:
            half = height / 2
            i = apex
            while 0 <= i + step < len(y):
                j = i + step
                if y[j] <= half:
                    fraction = (half - y[i]) / (y[j] - y[i])
                    return float(rt[i] + fraction * (rt[j] - rt[i]))
                i = j
            return None

        left, right = crossing(-1), crossing(1)
        return ChromatogramPeak(
            apex_rt=float(rt[apex]),
            start_rt=float(rt[0]),
            end_rt=float(rt[-1]),
            height=height,
            area=area,
            fwhm=None if left is None or right is None else right - left,
        )


def _rt_of(spectrum: Spectrum, index: int) -> float:
    """Retention time, falling back to the scan index when the reader gave none."""
    rt = getattr(spectrum, "rt", None)
    value = float(rt) if rt is not None else float(index)
    if not np.isfinite(value):
        raise SpxtacularError(f"Spectrum {index} has a nonfinite retention time")
    return value


def _time_metadata(present: list[bool]) -> dict[str, str]:
    """Keep missing-time scan indices distinct from retention times in seconds."""
    if any(present) and not all(present):
        raise SpxtacularError("Cannot mix retention times and scan indices. Supply retention times for every spectrum.")
    return {"rt_unit": "s" if all(present) else "scan_index"}


def _sorted_view(mz: NDArray[np.float64], *arrays: NDArray[np.float64] | None):
    """Return ``mz`` ascending plus the same permutation applied to ``arrays``.

    Sorting once per spectrum turns every subsequent target lookup into a binary
    search. On unsorted input (any timsTOF frame) the alternative is a full scan
    per target, which is what makes a many-target extraction expensive.
    """
    if mz.size > 1 and bool(np.any(mz[1:] < mz[:-1])):
        order = np.argsort(mz, kind="stable")
        return mz[order], [None if a is None else a[order] for a in arrays]
    return mz, list(arrays)


def extract_chromatogram(
    spectra: Iterable[Spectrum],
    *,
    mode: Literal["tic", "bpc"] = "tic",
    mz_range: tuple[float, float] | None = None,
) -> Chromatogram:
    """Total-ion or base-peak chromatogram over a run.

    Parameters
    ----------
    spectra:
        Any iterable of spectra, typically ``reader.ms1``. Consumed once.
    mode:
        ``"tic"`` sums each spectrum's intensity; ``"bpc"`` takes its maximum.
    mz_range:
        Optional ``(low, high)`` m/z window to restrict the sum to.

    Returns
    -------
    :class:`Chromatogram`
    """
    if mode not in ("tic", "bpc"):
        raise SpxtacularError(f"mode must be 'tic' or 'bpc', got {mode!r}")

    rts: list[float] = []
    rt_present: list[bool] = []
    values: list[float] = []

    for i, spec in enumerate(spectra):
        intensity = np.asarray(spec.intensity, dtype=np.float64)
        if mz_range is not None:
            mz = np.asarray(spec.mz, dtype=np.float64)
            keep = (mz >= mz_range[0]) & (mz <= mz_range[1])
            intensity = intensity[keep]

        rts.append(_rt_of(spec, i))
        rt_present.append(getattr(spec, "rt", None) is not None)
        if intensity.size == 0:
            values.append(0.0)
        else:
            values.append(float(intensity.sum() if mode == "tic" else intensity.max()))

    rt = np.asarray(rts, dtype=np.float64)
    inten = np.asarray(values, dtype=np.float64)
    order = np.argsort(rt, kind="stable")

    label = "TIC" if mode == "tic" else "Base peak"
    if mz_range is not None:
        label += f" ({mz_range[0]:g}-{mz_range[1]:g} m/z)"
    return Chromatogram(rt=rt[order], intensity=inten[order], label=label, meta=_time_metadata(rt_present))


def extract_xic(
    spectra: Iterable[Spectrum],
    targets: Sequence[float] | float,
    *,
    tolerance: float = 20.0,
    tolerance_unit: ToleranceUnit = "ppm",
    im_window: tuple[float, float] | None = None,
    aggregate: Aggregate = "sum",
) -> list[Chromatogram]:
    """Extracted ion chromatograms for one or more target m/z values.

    All targets are extracted in a **single pass** over ``spectra``, because the
    iterable is usually a reader that is expensive to walk and may not be
    replayable.

    Parameters
    ----------
    spectra:
        Any iterable of spectra, typically ``reader.ms1``. Consumed once.
    targets:
        One m/z, or a sequence of them.
    tolerance, tolerance_unit:
        Extraction window, ``"ppm"`` (default) or ``"da"``.
    im_window:
        Optional ``(low, high)`` ion-mobility window. On timsTOF data this is
        what makes a trace selective -- two co-eluting species at the same m/z
        usually separate in mobility. Spectra carrying no ion mobility cannot be
        gated, so they pass through ungated and a :class:`UserWarning` is
        raised; ``meta["im_window_applied"]`` then says whether the gate ever
        ran and ``meta["im_window_skipped"]`` how many spectra escaped it.
    aggregate:
        ``"sum"`` of the peaks in the window (the quantification convention), or
        ``"max"``.

    Returns
    -------
    One :class:`Chromatogram` per target, in the order given.
    """
    tol_unit = check_tolerance_unit(tolerance_unit)
    if aggregate not in ("sum", "max"):
        raise SpxtacularError(f"aggregate must be 'sum' or 'max', got {aggregate!r}")

    single = np.isscalar(targets)
    target_arr = np.atleast_1d(np.asarray(targets, dtype=np.float64))
    if target_arr.size == 0:
        return []

    if tol_unit == "ppm":
        lo_targets = target_arr * (1.0 - tolerance / 1e6)
        hi_targets = target_arr * (1.0 + tolerance / 1e6)
    else:
        lo_targets = target_arr - tolerance
        hi_targets = target_arr + tolerance

    rts: list[float] = []
    rt_present: list[bool] = []
    rows: list[NDArray[np.float64]] = []
    # An IM-less spectrum cannot be gated. Dropping it would silently shorten a
    # trace, so it passes through ungated -- but the caller has to be told, or a
    # window that was never applied looks like one that found nothing.
    im_gated = 0
    im_ungated = 0

    for i, spec in enumerate(spectra):
        mz = np.asarray(spec.mz, dtype=np.float64)
        intensity = np.asarray(spec.intensity, dtype=np.float64)
        im = None if spec.im is None else np.asarray(spec.im, dtype=np.float64)

        if im_window is not None:
            if im is None:
                im_ungated += 1
            else:
                keep = (im >= im_window[0]) & (im <= im_window[1])
                mz, intensity = mz[keep], intensity[keep]
                im_gated += 1

        mz, (intensity,) = _sorted_view(mz, intensity)  # type: ignore[assignment]

        row = np.zeros(target_arr.size, dtype=np.float64)
        if mz.size:
            lo = np.searchsorted(mz, lo_targets, side="left")
            hi = np.searchsorted(mz, hi_targets, side="right")
            for k in range(target_arr.size):
                seg = intensity[lo[k] : hi[k]]
                if seg.size:
                    # Summed directly rather than differencing a cumulative sum:
                    # the window holds a handful of peaks, so this is both faster
                    # and free of the cancellation error a cumsum accumulates
                    # across tens of thousands of values.
                    row[k] = float(seg.sum() if aggregate == "sum" else seg.max())
        rows.append(row)
        rts.append(_rt_of(spec, i))
        rt_present.append(getattr(spec, "rt", None) is not None)

    if im_ungated:
        if im_gated:
            warnings.warn(
                f"im_window={im_window} was not applied to {im_ungated} of {im_ungated + im_gated} spectra: "
                "they carry no ion mobility, so their peaks were counted ungated.",
                stacklevel=2,
            )
        else:
            warnings.warn(
                f"im_window={im_window} was requested but no spectrum carries ion mobility; "
                "the window was not applied.",
                stacklevel=2,
            )

    rt = np.asarray(rts, dtype=np.float64)
    order = np.argsort(rt, kind="stable")
    matrix = np.vstack(rows)[order] if rows else np.zeros((0, target_arr.size))

    time_metadata = _time_metadata(rt_present)
    out = [
        Chromatogram(
            rt=rt[order],
            intensity=matrix[:, k] if matrix.size else np.zeros(0),
            label=f"m/z {target_arr[k]:.4f}",
            mz=float(target_arr[k]),
            tolerance=float(tolerance),
            tolerance_unit=tol_unit,
            meta={
                **time_metadata,
                "im_window": im_window,
                "im_window_applied": im_gated > 0,
                "im_window_skipped": im_ungated,
                "aggregate": aggregate,
            },
        )
        for k in range(target_arr.size)
    ]
    return out[:1] if single else out
