"""MGF, MS2, and MSP peak-list reading and writing — pure standard library.

Unlike the Bruker, mzML, and Thermo readers, nothing here is behind an optional
extra. MGF, MS2, and MSP (the NIST spectral-library format) are plain text and
are parsed and written with nothing but the standard library plus numpy. All
three formats are always available.

All three hold fragmentation spectra only, so every spectrum read back is an
:class:`~spxtacular.core.MsnSpectrum` with ``ms_level=2`` and
``spectrum_type=SpectrumType.CENTROID``.

Reading::

    from spxtacular import MgfReader, Ms2Reader, MspReader

    with MgfReader("run.mgf") as reader:      # .mgf.gz works too
        for spec in reader:
            print(spec.precursors[0].precursor_mz, len(spec))

Writing::

    from spxtacular import write_mgf, write_ms2, write_msp

    write_mgf(spectra, "out.mgf")
    write_ms2(spectra, "out.ms2.gz")          # gzipped by suffix
    write_msp(spectra, "library.msp")
"""

from __future__ import annotations

import gzip
import os
import re
from collections import deque
from collections.abc import Callable, Generator, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import TracebackType
from typing import IO, Any, BinaryIO, Self

import numpy as np
from tacular.constants import PROTON_MASS
from tacular.types import Polarity

from ._peak_annotations import peak_list_annotation_texts, per_spectrum
from ._scan_lookup import IdIndex, build_id_index, by_sage_scannr, check_ms_level, check_scan_number
from .core import MsnSpectrum, Precursor, Spectrum, SpectrumType
from .errors import SpxtacularError
from .ionization import DEPROTONATED, PROTONATED, IonizationModel, IonizationModelLike, resolve_ionization_model
from .utils import format_precursor_charge, signed_precursor_charge

__all__ = ["MgfReader", "Ms2Reader", "MspReader", "PeakListLookup", "write_mgf", "write_ms2", "write_msp"]


# ---------------------------------------------------------------------------
# Low-level text helpers
# ---------------------------------------------------------------------------

_GZIP_MAGIC = b"\x1f\x8b"

# Lines opening with one of these are comments in the wild (Mascot uses ``#``,
# MS2 writers have used all four). They are skipped wherever they appear.
_COMMENT_PREFIXES = "#;!/"

_FLOAT_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
_INT_RE = re.compile(r"[-+]?\d+")
# Unsigned: after a word, as in "HCD-35", the dash joins words, it is not a minus sign.
_ENERGY_RE = re.compile(r"(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
_CHARGE_RE = re.compile(r"^([-+]?)(\d+)([-+]?)$")
# Peak lines are whitespace separated; some writers use commas.
_PEAK_SPLIT_RE = re.compile(r"[\s,]+")


def _is_gzip(path: Path) -> bool:
    """True when the file starts with the gzip magic bytes."""
    with open(path, "rb") as fh:
        return fh.read(2) == _GZIP_MAGIC


_UTF8_BOM = b"\xef\xbb\xbf"


def _open_binary(path: Path) -> gzip.GzipFile | BinaryIO:
    """Open a peak-list file as bytes, transparently decompressing gzip."""
    if _is_gzip(path):
        return gzip.GzipFile(path, "rb")
    return open(path, "rb")


def _iter_raw_lines(handle: gzip.GzipFile | BinaryIO, *, chunk_size: int = 1 << 16) -> Iterator[bytes]:
    """Yield the lines of a binary handle, each with its ending, split the way text mode splits them.

    Iterating a binary handle splits on ``\\n`` only, so a file with bare ``\\r`` endings
    is one long line there but many lines to :func:`_open_text`, which reads with universal
    newlines. The native-id index reads binary (it needs byte offsets) and must see the same
    lines the iterator sees, so it reads through this: ``\\n``, ``\\r\\n`` and a bare
    ``\\r`` each end a line. It reads in chunks, so a file with no ``\\n`` at all is never
    held whole.
    """
    tail = b""
    while chunk := handle.read(chunk_size):
        lines = (tail + chunk).splitlines(keepends=True)
        # Only a line that ends in "\n" is known to be whole: one with no ending may go on in
        # the next chunk, and after a final "\r" the next chunk may open with its "\n".
        tail = b"" if lines[-1].endswith(b"\n") else lines.pop()
        yield from lines
    if tail:
        yield tail


def _open_text(path: Path) -> IO[str]:
    """Open a peak-list file for reading, transparently decompressing gzip.

    Detection is by magic bytes, so a gzipped file keeps working under any name.
    Undecodable bytes are replaced rather than raising — vendor TITLE lines carry
    all sorts of encodings and a spectrum file should not be unreadable over one.
    A UTF-8 byte order mark at the start is dropped (``utf-8-sig``), as the
    mzSpecLib reader does, so it never sticks to the first line.
    """
    if _is_gzip(path):
        return gzip.open(path, "rt", encoding="utf-8-sig", errors="replace")
    return open(path, encoding="utf-8-sig", errors="replace")


@contextmanager
def _open_text_write(path: Path) -> Generator[IO[str], None, None]:
    """Replace the destination only after all records have been written.

    The temporary file lives beside the destination for an atomic rename.
    This also permits streaming from and writing to the same source path.
    """
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as temporary:
        staged = Path(temporary.name)
    try:
        if path.suffix.lower() == ".gz":
            with gzip.open(staged, "wt", encoding="utf-8", newline="\n") as handle:
                yield handle
        else:
            with open(staged, "w", encoding="utf-8", newline="\n") as handle:
                yield handle
        if path.exists():
            staged.chmod(path.stat().st_mode & 0o777)
        os.replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)


def _fmt(value: float) -> str:
    """Format a float at repr precision, so a write→read round trip is exact."""
    return repr(float(value))


def _parse_float(text: str, *, field_name: str, path: Path, line_no: int) -> float:
    try:
        return float(text)
    except ValueError:
        raise SpxtacularError(f"{path}:{line_no}: could not parse {field_name} from {text!r}") from None


def _first_float(text: str, *, field_name: str, path: Path, line_no: int) -> float:
    """Leading float of a value, tolerating ranges such as ``"120.5-130.5"``."""
    match = _FLOAT_RE.match(text.strip())
    if match is None:
        raise SpxtacularError(f"{path}:{line_no}: could not parse {field_name} from {text!r}")
    return float(match.group())


def _first_energy(text: str, *, field_name: str, path: Path, line_no: int) -> float:
    """Collision energy from a value, with or without an activation name.

    A value that starts with a number keeps it, sign included (``"-35"`` is
    -35.0). Otherwise the first number anywhere is taken, because libraries
    often put the activation name first: ``"HCD 35%"``, ``"CID 35"``,
    ``"NCE_15_30_47"``, ``"HCD (NCE 20-30-40%)"``. A stepped energy keeps its
    first step.
    """
    match = _FLOAT_RE.match(text.strip())
    if match is not None:
        return float(match.group())
    match = _ENERGY_RE.search(text)
    if match is None:
        raise SpxtacularError(f"{path}:{line_no}: could not parse {field_name} from {text!r}")
    return float(match.group())


def _first_int(text: str, *, field_name: str, path: Path, line_no: int) -> int:
    """Leading integer of a value, tolerating ranges such as ``"1024-1030"``."""
    match = _INT_RE.match(text.strip())
    if match is None:
        raise SpxtacularError(f"{path}:{line_no}: could not parse {field_name} from {text!r}")
    return int(match.group())


def _scan_int(text: str, *, path: Path, line_no: int) -> int:
    """Parse a scan number from common MGF ``SCANS`` representations.

    Numeric values and ranges keep their leading integer. Some producers use
    identifiers such as ``F1:2478`` or ``scan=2478``. For those values, the
    final integer is the native scan number.
    """
    token = text.strip()
    leading = _INT_RE.match(token)
    if leading is not None:
        return int(leading.group())
    matches = list(_INT_RE.finditer(token))
    if matches:
        return int(matches[-1].group())
    raise SpxtacularError(f"{path}:{line_no}: could not parse SCANS from {text!r}")


# Per-peak charge marker for "not assigned", which an MGF ion line writes as no token.
_UNASSIGNED_CHARGE = -1


def _parse_charge(text: str, *, path: Path, line_no: int) -> int:
    """Parse one charge token: ``2``, ``2+``, ``+2``, ``3-`` all work.

    A trailing (or leading) ``-`` yields a negative charge, which is how both
    formats encode negative-mode data. Multi-charge values (``"2+ and 3+"``,
    ``"2+,3+"``) are reduced to their first entry by :func:`_first_charge`.
    """
    token = text.strip()
    match = _CHARGE_RE.match(token)
    if match is None:
        raise SpxtacularError(f"{path}:{line_no}: could not parse charge from {text!r}")
    lead, digits, trail = match.groups()
    sign = trail or lead or "+"
    return -int(digits) if sign == "-" else int(digits)


def _peak_charge(text: str, *, path: Path, line_no: int) -> int:
    """Parse an ion line's charge token, reading ``0`` as unassigned.

    A converter that has no charge for a peak writes ``0`` (or ``0+``) rather than
    leaving the column out. Here 0 means a decharged spectrum's neutral masses, and
    :func:`_check_writable` refuses to write one, so a 0 token would otherwise read
    back as a spectrum this package cannot write out again. It is read as the
    unassigned marker instead, the same remapping
    :class:`~spxtacular.thermo.ThermoReader` applies to a vendor "charge unknown".

    Every other token is read as written, sign included, which the format neither
    requires nor forbids: rule 7 of Matrix Science's *Data file format* says only
    "The third value is fragment charge, which is optional"
    (https://www.matrixscience.com/help/data_file_help.html), and says nothing about a
    sign on that column. A ``1-`` token therefore arrives as ``-1``, the same value
    this package uses for "no charge given", and nothing in the file can separate the
    two - see :class:`MgfReader` for why files written by 0.5.0 to 0.9.5 make that
    collision common.
    """
    charge = _parse_charge(text, path=path, line_no=line_no)
    return _UNASSIGNED_CHARGE if charge == 0 else charge


def _first_charge(text: str, *, path: Path, line_no: int) -> int | None:
    """First charge of a possibly multi-charge value; ``None`` if there is none.

    MGF permits ``CHARGE=2+ and 3+`` (and converters emit ``CHARGE=2+,3+``).
    Only the first state is kept — ``Precursor.charge`` is a single value.
    """
    tokens = [t for t in re.split(r"[\s,;]+", text.strip()) if t and t.lower() != "and"]
    if not tokens:
        return None
    return _parse_charge(tokens[0], path=path, line_no=line_no)


def _polarity_of(charge: int | None) -> Polarity | None:
    """Polarity implied by a signed charge — neither format states it outright."""
    if charge is None or charge == 0:
        return None
    return "negative" if charge < 0 else "positive"


# ---------------------------------------------------------------------------
# MGF parsing
# ---------------------------------------------------------------------------


@dataclass
class _MgfBlock:
    """One ``BEGIN IONS`` … ``END IONS`` block, mid-parse."""

    begin_line: int
    # header key (upper-cased) -> (raw value, line number it was seen on)
    headers: dict[str, tuple[str, int]] = field(default_factory=dict)
    mz: list[float] = field(default_factory=list)
    intensity: list[float] = field(default_factory=list)
    charge: list[int | None] = field(default_factory=list)


def _iter_mgf(lines: Iterable[str], path: Path, *, first_line: int = 1) -> Iterator[tuple[int, MsnSpectrum]]:
    """Yield ``(line of BEGIN IONS, spectrum)`` per ``BEGIN IONS`` block."""
    block: _MgfBlock | None = None

    for line_no, raw in enumerate(lines, start=first_line):
        line = raw.strip()
        if not line or line[0] in _COMMENT_PREFIXES:
            continue

        upper = line.upper()
        if upper == "BEGIN IONS":
            if block is not None:
                raise SpxtacularError(
                    f"{path}:{line_no}: 'BEGIN IONS' inside the spectrum block opened at "
                    f"line {block.begin_line} (missing 'END IONS')"
                )
            block = _MgfBlock(begin_line=line_no)
            continue

        if upper == "END IONS":
            if block is None:
                raise SpxtacularError(f"{path}:{line_no}: 'END IONS' without a matching 'BEGIN IONS'")
            yield block.begin_line, _mgf_spectrum(block, path=path)
            block = None
            continue

        if block is None:
            # Global headers (``SEARCH=MIS``, ``CHARGE=2+,3+``, …) and any stray
            # text between blocks. Deliberately ignored rather than rejected.
            continue

        # A quoted tail is a peak annotation (``100.0 25.0 "b2/0.1"``), written by
        # write_mgf(annotations=...) and other tools. It is skipped, not parsed. It
        # can hold "=" (a SMILES in ``s{CC(=O)O}``), so only the text before the
        # quote decides header vs peak; a header keeps its whole value (a quoted
        # TITLE stays intact).
        quote = line.find('"')
        head = line if quote < 0 else line[:quote]
        if "=" in head:
            key, _, value = line.partition("=")
            block.headers[key.strip().upper()] = (value.strip(), line_no)
            continue
        line = head.rstrip()
        parts = _PEAK_SPLIT_RE.split(line)
        if len(parts) < 2:
            raise SpxtacularError(f"{path}:{line_no}: expected 'mz intensity' on an ion line, got {line!r}")
        block.mz.append(_parse_float(parts[0], field_name="peak m/z", path=path, line_no=line_no))
        block.intensity.append(_parse_float(parts[1], field_name="peak intensity", path=path, line_no=line_no))
        # A third column is an optional per-peak charge (``100.0 25.0 1+``).
        block.charge.append(_peak_charge(parts[2], path=path, line_no=line_no) if len(parts) > 2 else None)

    if block is not None:
        raise SpxtacularError(f"{path}:{block.begin_line}: unterminated spectrum block (missing 'END IONS')")


def _mgf_spectrum(block: _MgfBlock, *, path: Path) -> MsnSpectrum:
    """Build an :class:`MsnSpectrum` from a finished MGF block."""
    headers = block.headers

    precursor_mz: float | None = None
    precursor_intensity = 0.0
    if "PEPMASS" in headers:
        value, line_no = headers["PEPMASS"]
        parts = _PEAK_SPLIT_RE.split(value.strip())
        if not parts or not parts[0]:
            raise SpxtacularError(f"{path}:{line_no}: PEPMASS has no m/z value")
        precursor_mz = _parse_float(parts[0], field_name="PEPMASS m/z", path=path, line_no=line_no)
        if len(parts) > 1 and parts[1]:
            precursor_intensity = _parse_float(parts[1], field_name="PEPMASS intensity", path=path, line_no=line_no)

    charge: int | None = None
    if "CHARGE" in headers:
        value, line_no = headers["CHARGE"]
        charge = _first_charge(value, path=path, line_no=line_no)

    scan_number: int | None = None
    if "SCANS" in headers:
        value, line_no = headers["SCANS"]
        scan_number = _scan_int(value, path=path, line_no=line_no)

    rt: float | None = None
    if "RTINSECONDS" in headers:
        value, line_no = headers["RTINSECONDS"]
        rt = _first_float(value, field_name="RTINSECONDS", path=path, line_no=line_no)
    elif "RTINMINUTES" in headers:
        # Not in the Matrix Science description of MGF, but written by enough
        # converters to be worth honouring. MsnSpectrum.rt is always seconds.
        value, line_no = headers["RTINMINUTES"]
        rt = _first_float(value, field_name="RTINMINUTES", path=path, line_no=line_no) * 60.0

    title = headers["TITLE"][0] if "TITLE" in headers else None

    precursors = None
    if precursor_mz is not None:
        precursors = [
            Precursor(
                precursor_mz=precursor_mz,
                intensity=precursor_intensity,
                charge=charge,
                im=None,
                is_monoisotopic=None,
            )
        ]

    # Per-peak charges are kept when any peak carries one; a peak without a token,
    # and one whose token is 0, are unassigned (-1), the same marker ``deconvolute``
    # uses. A block where no peak has a token has no charge array.
    charge_array: np.ndarray | None = None
    if block.mz and any(z is not None for z in block.charge):
        charge_array = np.asarray([_UNASSIGNED_CHARGE if z is None else z for z in block.charge], dtype=np.int32)

    return MsnSpectrum(
        mz=np.asarray(block.mz, dtype=np.float64),
        intensity=np.asarray(block.intensity, dtype=np.float64),
        charge=charge_array,
        im=None,
        spectrum_type=SpectrumType.CENTROID,
        scan_number=scan_number,
        ms_level=2,
        native_id=title,
        rt=rt,
        polarity=_polarity_of(charge),
        precursors=precursors,
    )


# ---------------------------------------------------------------------------
# MS2 parsing
# ---------------------------------------------------------------------------

# ``I`` info keys this reader understands, upper-cased. Everything else is kept
# out of the spectrum rather than guessed at.
_MS2_RTIME_KEYS = frozenset({"RTIME", "RETTIME"})


@dataclass
class _Ms2Block:
    """One ``S`` scan record, mid-parse."""

    scan_line: int
    scan_number: int | None = None
    precursor_mz: float | None = None
    precursor_intensity: float = 0.0
    charges: list[int] = field(default_factory=list)
    rt: float | None = None
    injection_time: float | None = None
    total_ion_current: float | None = None
    activation_type: str | None = None
    native_id: str | None = None
    mz: list[float] = field(default_factory=list)
    intensity: list[float] = field(default_factory=list)


def _iter_ms2(lines: Iterable[str], path: Path, *, first_line: int = 1) -> Iterator[tuple[int, MsnSpectrum]]:
    """Yield ``(line of the S record, spectrum)`` per ``S`` record."""
    block: _Ms2Block | None = None

    for line_no, raw in enumerate(lines, start=first_line):
        line = raw.strip()
        if not line or line[0] in _COMMENT_PREFIXES:
            continue

        fields = line.split()
        tag = fields[0].upper()

        if tag == "H":  # file-level header
            continue
        if tag == "D":  # per-scan analysis data (charge-state predictions, …)
            continue

        if tag == "S":
            if block is not None:
                yield block.scan_line, _ms2_spectrum(block)
            if len(fields) < 4:
                raise SpxtacularError(
                    f"{path}:{line_no}: expected 'S <first_scan> <last_scan> <precursor_mz>', got {line!r}"
                )
            block = _Ms2Block(
                scan_line=line_no,
                scan_number=_first_int(fields[1], field_name="scan number", path=path, line_no=line_no),
                precursor_mz=_parse_float(fields[3], field_name="precursor m/z", path=path, line_no=line_no),
            )
            continue

        if block is None:
            raise SpxtacularError(f"{path}:{line_no}: {line!r} appears before any 'S' scan line")

        if tag == "Z":
            if len(fields) < 2:
                raise SpxtacularError(f"{path}:{line_no}: expected 'Z <charge> <mass>', got {line!r}")
            # Repeated Z lines mean several candidate charge states; all are
            # parsed (so a malformed one still errors) and the first is used.
            block.charges.append(_parse_charge(fields[1], path=path, line_no=line_no))
            continue

        if tag == "I":
            if len(fields) < 3:
                continue  # a key with no value — nothing to record
            key = fields[1].upper()
            # Keep the value verbatim: re-joining split fields would collapse runs of whitespace.
            value = line.split(None, 2)[2]
            if key in _MS2_RTIME_KEYS:
                # RTime is minutes in every writer that emits it; rt is seconds.
                block.rt = _first_float(value, field_name=fields[1], path=path, line_no=line_no) * 60.0
            elif key == "IONINJECTIONTIME":
                block.injection_time = _first_float(value, field_name=fields[1], path=path, line_no=line_no)
            elif key == "PRECURSORINT":
                block.precursor_intensity = _first_float(value, field_name=fields[1], path=path, line_no=line_no)
            elif key == "TIC":
                block.total_ion_current = _first_float(value, field_name=fields[1], path=path, line_no=line_no)
            elif key == "ACTIVATIONTYPE":
                block.activation_type = value
            elif key == "NATIVEID":
                block.native_id = value
            continue

        # Anything else must be an ion line.
        if len(fields) < 2:
            raise SpxtacularError(f"{path}:{line_no}: expected 'mz intensity' on an ion line, got {line!r}")
        block.mz.append(_parse_float(fields[0], field_name="peak m/z", path=path, line_no=line_no))
        block.intensity.append(_parse_float(fields[1], field_name="peak intensity", path=path, line_no=line_no))

    if block is not None:
        yield block.scan_line, _ms2_spectrum(block)


def _ms2_spectrum(block: _Ms2Block) -> MsnSpectrum:
    """Build an :class:`MsnSpectrum` from a finished MS2 ``S`` record."""
    charge = block.charges[0] if block.charges else None
    precursors = None
    if block.precursor_mz is not None:
        precursors = [
            Precursor(
                precursor_mz=block.precursor_mz,
                intensity=block.precursor_intensity,
                charge=charge,
                im=None,
                is_monoisotopic=None,
            )
        ]
    return MsnSpectrum(
        mz=np.asarray(block.mz, dtype=np.float64),
        intensity=np.asarray(block.intensity, dtype=np.float64),
        charge=None,
        im=None,
        spectrum_type=SpectrumType.CENTROID,
        scan_number=block.scan_number,
        ms_level=2,
        native_id=(
            block.native_id
            if block.native_id is not None
            else f"scan={block.scan_number}"
            if block.scan_number is not None
            else None
        ),
        rt=block.rt,
        injection_time=block.injection_time,
        total_ion_current=block.total_ion_current,
        polarity=_polarity_of(charge),
        activation_type=block.activation_type,
        precursors=precursors,
    )


# ---------------------------------------------------------------------------
# MSP parsing
# ---------------------------------------------------------------------------

# MSP has no formal spec, and the proteomics (NIST peptide libraries) and
# metabolomics (MoNA, GNPS, MS-DIAL) dialects spell their headers differently:
# ``Num Peaks`` vs ``Num peaks``, ``PrecursorMZ`` vs ``PRECURSORMZ`` vs
# ``Precursor_mz``, ``Ion_mode`` vs ``IONMODE``. Keys are therefore normalised
# by upper-casing and dropping spaces/underscores/hyphens before lookup.
_MSP_KEY_STRIP_RE = re.compile(r"[\s_\-]+")


def _msp_key(key: str) -> str:
    return _MSP_KEY_STRIP_RE.sub("", key).upper()


_MSP_NUM_PEAKS_KEY = "NUMPEAKS"

# ``Comment:`` in NIST peptide libraries is a run of space-separated
# ``Key=value`` pairs, values optionally double-quoted.
_MSP_COMMENT_PAIR_RE = re.compile(r'([\w./-]+)=("[^"]*"|\S+)')

# A trailing ``/2`` on a peptide ``Name`` is the precursor charge.
_MSP_NAME_CHARGE_RE = re.compile(r"/(\d+)\s*$")


@dataclass
class _MspBlock:
    """One MSP record, mid-parse."""

    start_line: int
    # normalised header key -> (raw value, line number it was seen on)
    headers: dict[str, tuple[str, int]] = field(default_factory=dict)
    num_peaks: int | None = None
    num_peaks_line: int = 0
    mz: list[float] = field(default_factory=list)
    intensity: list[float] = field(default_factory=list)


def _iter_msp(lines: Iterable[str], path: Path, *, first_line: int = 1) -> Iterator[tuple[int, MsnSpectrum]]:
    """Yield ``(first line of the record, spectrum)`` per MSP record.

    MSP records have no BEGIN/END markers: a record is header lines up to
    ``Num Peaks: N``, then exactly N peaks. Parsing is count-driven — the
    declared count is both metadata and the record terminator, so a mismatch in
    either direction is a structural error, not a guess.
    """
    block: _MspBlock | None = None

    for line_no, raw in enumerate(lines, start=first_line):
        line = raw.strip()
        if line and line[0] in _COMMENT_PREFIXES:
            continue

        if block is not None and block.num_peaks is not None:
            # Inside the peak list. A blank line here means the record declared
            # more peaks than it holds.
            if not line:
                raise SpxtacularError(
                    f"{path}:{line_no}: record starting at line {block.start_line} declares "
                    f"{block.num_peaks} peaks but ends after {len(block.mz)}"
                )
            # Several peaks may share a line, semicolon-separated (NIST allows
            # it). Within one chunk the first two tokens are m/z and intensity;
            # anything after — usually a quoted annotation — is ignored.
            for chunk in line.split(";"):
                chunk = chunk.strip()
                if not chunk:
                    continue
                if len(block.mz) >= block.num_peaks:
                    raise SpxtacularError(
                        f"{path}:{line_no}: record starting at line {block.start_line} declares "
                        f"{block.num_peaks} peaks but holds more"
                    )
                parts = _PEAK_SPLIT_RE.split(chunk)
                if len(parts) < 2:
                    raise SpxtacularError(f"{path}:{line_no}: expected 'mz intensity' on a peak line, got {chunk!r}")
                block.mz.append(_parse_float(parts[0], field_name="peak m/z", path=path, line_no=line_no))
                block.intensity.append(_parse_float(parts[1], field_name="peak intensity", path=path, line_no=line_no))
            if len(block.mz) == block.num_peaks:
                yield block.start_line, _msp_spectrum(block, path=path)
                block = None
            continue

        if not line:
            if block is not None:
                raise SpxtacularError(
                    f"{path}:{block.start_line}: record has no 'Num Peaks' line before the blank line at line {line_no}"
                )
            continue

        key, sep, value = line.partition(":")
        if not sep:
            raise SpxtacularError(f"{path}:{line_no}: expected a 'Key: value' header line, got {line!r}")
        if block is None:
            block = _MspBlock(start_line=line_no)
        normalised = _msp_key(key)
        if normalised == _MSP_NUM_PEAKS_KEY:
            block.num_peaks = _first_int(value, field_name="Num Peaks", path=path, line_no=line_no)
            block.num_peaks_line = line_no
            if block.num_peaks < 0:
                raise SpxtacularError(f"{path}:{line_no}: negative 'Num Peaks' count {block.num_peaks}")
            if block.num_peaks == 0:
                yield block.start_line, _msp_spectrum(block, path=path)
                block = None
        else:
            block.headers[normalised] = (value.strip(), line_no)

    if block is not None:
        if block.num_peaks is None:
            raise SpxtacularError(f"{path}:{block.start_line}: record has no 'Num Peaks' line before end of file")
        raise SpxtacularError(
            f"{path}:{block.start_line}: record declares {block.num_peaks} peaks "
            f"but the file ends after {len(block.mz)}"
        )


def _msp_comment_pairs(block: _MspBlock) -> dict[str, str]:
    """``Key=value`` pairs of the ``Comment:``/``Comments:`` header, keys upper-cased."""
    for key in ("COMMENT", "COMMENTS"):
        if key in block.headers:
            value, _ = block.headers[key]
            return {k.upper(): v.strip('"') for k, v in _MSP_COMMENT_PAIR_RE.findall(value)}
    return {}


def _msp_spectrum(block: _MspBlock, *, path: Path) -> MsnSpectrum:
    """Build an :class:`MsnSpectrum` from a finished MSP record."""
    headers = block.headers
    comment = _msp_comment_pairs(block)

    def header(*keys: str) -> tuple[str, int] | None:
        for key in keys:
            if key in headers:
                return headers[key]
        return None

    name = header("NAME")
    native_id = name[0] if name is not None else None

    precursor_mz: float | None = None
    found = header("PRECURSORMZ", "PRECURSORM/Z")
    if found is not None:
        precursor_mz = _first_float(found[0], field_name="PrecursorMZ", path=path, line_no=found[1])
    elif "PARENT" in comment:
        precursor_mz = _first_float(comment["PARENT"], field_name="Comment Parent", path=path, line_no=block.start_line)

    charge: int | None = None
    found = header("CHARGE")
    if found is not None:
        charge = _first_charge(found[0], path=path, line_no=found[1])
    elif "CHARGE" in comment:
        charge = _first_charge(comment["CHARGE"], path=path, line_no=block.start_line)
    elif native_id is not None:
        match = _MSP_NAME_CHARGE_RE.search(native_id)
        if match is not None:
            charge = int(match.group(1))

    polarity: Polarity | None = None
    found = header("IONMODE", "POLARITY")
    if found is not None:
        mode = found[0].strip().upper()
        if mode.startswith("P"):
            polarity = "positive"
        elif mode.startswith("N"):
            polarity = "negative"
    if polarity is None:
        polarity = _polarity_of(charge)

    # MSP has no retention-time unit convention — NIST peptide libraries write
    # seconds, most metabolomics exporters write minutes. The value is kept
    # exactly as given rather than silently guessed at; know your library.
    rt: float | None = None
    found = header("RETENTIONTIME", "RT")
    if found is not None:
        rt = _first_float(found[0], field_name="RetentionTime", path=path, line_no=found[1])
    elif "RT" in comment:
        rt = _first_float(comment["RT"], field_name="Comment RT", path=path, line_no=block.start_line)

    collision_energy: float | None = None
    found = header("COLLISIONENERGY", "CE")
    if found is not None:
        # Real files hold "35", "35 eV", "HCD 35%": the first number is the energy.
        collision_energy = _first_energy(found[0], field_name="Collision_energy", path=path, line_no=found[1])
    elif "CE" in comment:
        collision_energy = _first_energy(comment["CE"], field_name="Comment CE", path=path, line_no=block.start_line)

    precursors = None
    if precursor_mz is not None:
        precursors = [
            Precursor(
                precursor_mz=precursor_mz,
                intensity=0.0,
                charge=charge,
                im=None,
                is_monoisotopic=None,
            )
        ]

    return MsnSpectrum(
        mz=np.asarray(block.mz, dtype=np.float64),
        intensity=np.asarray(block.intensity, dtype=np.float64),
        charge=None,
        im=None,
        spectrum_type=SpectrumType.CENTROID,
        scan_number=None,
        ms_level=2,
        native_id=native_id,
        rt=rt,
        polarity=polarity,
        collision_energy=collision_energy,
        precursors=precursors,
    )


# ---------------------------------------------------------------------------
# Lookup object
# ---------------------------------------------------------------------------


class PeakListLookup:
    """Iterable + index-accessible spectra from a peak-list file.

    Iteration yields spectra filtered to ``ms_level`` (if given). Since MGF and
    MS2 hold fragmentation spectra only, ``reader.ms1`` is a valid but always
    empty walk, and ``reader.ms2`` yields the whole file.

    Index access (``lookup[int]`` or ``lookup[str]``) fetches by 0-based position
    in the file or by ``native_id``, and is *not* level-filtered (matching
    ``MzmlSpectraLookup``). The ``int`` form streams from the start of the file,
    so it is O(n) — iterate when you want every spectrum. The ``str`` form uses
    the reader's native-id index (built by one pass on first use, then a seek per
    lookup) and returns the first spectrum with that ``native_id``, even if
    several share it.
    """

    def __init__(self, reader: _PeakListReader, *, ms_level: int | None = None) -> None:
        self._reader = reader
        self._ms_level = ms_level

    def __iter__(self) -> Iterator[MsnSpectrum]:
        for spec in self._reader._iter_spectra():
            if self._ms_level is not None and spec.ms_level != self._ms_level:
                continue
            yield spec

    def __getitem__(self, key: int | str) -> MsnSpectrum:
        """Fetch a single spectrum by 0-based index or native ID string.

        A string key tries the native-id index first, which seeks straight to the record.
        The index is only a fast path: whenever it cannot answer — it holds no entry for
        this id, or building it failed because something later in the file is unreadable —
        the search below runs instead, streaming the file and returning the first spectrum
        whose ``native_id`` equals the key. That is what this method did before the index
        existed, so a lookup that worked without the index still works with it: a damaged
        record *after* the one asked for, and a non-string key such as ``None`` matching a
        record that has no native id, both behave as they did.

        A key that no record matches therefore costs a full pass, as it did before, plus
        the index build. :meth:`_PeakListReader.get_by_native_id` and
        :meth:`_PeakListReader.get_by_scan` have no such fallback and are unchanged.
        """
        if isinstance(key, int):
            if key < 0:
                raise IndexError(f"negative indices are not supported by {type(self._reader).__name__}: {key}")
            for i, spec in enumerate(self._reader._iter_spectra()):
                if i == key:
                    return spec
            raise IndexError(f"spectrum index {key} out of range for {self._reader.path}")
        if isinstance(key, str):
            try:
                return self._reader._get_first_by_native_id(key)
            except (KeyError, ValueError, OSError, EOFError):
                # Every way the index can fail to answer: KeyError (no entry for this id),
                # SpxtacularError and UnicodeDecodeError (ValueError — an unreadable record
                # elsewhere in the file), OSError and its gzip.BadGzipFile, EOFError (a
                # truncated gzip stream). Nothing is swallowed: if the id really is absent
                # or the file really is damaged where it matters, the search below raises
                # it, with the message this method has always produced.
                pass
        for spec in self._reader._iter_spectra():
            if spec.native_id == key:
                return spec
        raise KeyError(f"no spectrum with native_id {key!r} in {self._reader.path}")


# ---------------------------------------------------------------------------
# Readers
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Record:
    """Where one record starts: byte offset in the (decompressed) file, and 1-based line number."""

    offset: int
    line: int


class _PeakListReader:
    """Shared plumbing for the text peak-list readers.

    Every walk streams its own file handle, so iterations are independent and may
    be nested; :meth:`open` and :meth:`close` exist for interface symmetry with
    the other readers and hold nothing open.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._n_spectra: int | None = None
        self._index: IdIndex[_Record] | None = None
        self._index_stamp: tuple[int, int] | None = None
        self._first_ids: dict[str, _Record] = {}

    # -- interface symmetry with DReader / MzmlReader -------------------------

    def open(self) -> None:
        """Check the file is present. No handle is held — each walk opens its own."""
        if not self.path.exists():
            raise FileNotFoundError(f"{type(self).__name__}: no such file: {self.path}")

    def close(self) -> None:
        """No-op — peak-list readers never hold a file handle between walks."""

    def __enter__(self) -> Self:
        self.open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    # -- format hooks --------------------------------------------------------

    def _parse_records(self, lines: Iterable[str], *, first_line: int = 1) -> Iterator[tuple[int, MsnSpectrum]]:
        """Yield ``(first line of the record, spectrum)`` for each record in ``lines``."""
        raise NotImplementedError

    def _parse(self, handle: IO[str]) -> Iterator[MsnSpectrum]:
        return (spec for _, spec in self._parse_records(handle))

    def _is_record_start(self, line: str) -> bool:
        raise NotImplementedError

    # -- public API ----------------------------------------------------------

    def _iter_spectra(self) -> Iterator[MsnSpectrum]:
        with _open_text(self.path) as handle:
            yield from self._parse(handle)

    def __iter__(self) -> Iterator[MsnSpectrum]:
        """Every spectrum in the file, in file order."""
        return self._iter_spectra()

    def __len__(self) -> int:
        """Number of spectra in the file.

        Counted with one pass that only looks at record-start lines (no peaks are
        parsed), then cached — so it is cheap, but not free, on first call.
        """
        if self._n_spectra is None:
            with _open_text(self.path) as handle:
                self._n_spectra = sum(1 for line in handle if self._is_record_start(line.strip()))
        return self._n_spectra

    def __getitem__(self, key: int | str) -> MsnSpectrum:
        """Fetch a single spectrum by 0-based index or native ID string."""
        return PeakListLookup(self)[key]

    # -- lookup by scan number / native id -----------------------------------

    def _walk_records(self) -> Iterator[tuple[int | None, str | None, _Record]]:
        """One full parse, yielding each record's scan number, native id and position."""
        # (line number, byte offset) of lines read but not yet claimed by a record.
        # A record is yielded after its last line is read, so this holds about one
        # record's worth of lines.
        pending: deque[tuple[int, int]] = deque()

        def lines(handle: gzip.GzipFile | BinaryIO) -> Iterator[str]:
            offset = 0
            for line_no, raw in enumerate(_iter_raw_lines(handle), start=1):
                # A byte order mark is not part of the first line: start that line after it,
                # so the offset of a record on line 1 seeks past the mark, as text mode reads.
                bom = len(_UTF8_BOM) if line_no == 1 and raw.startswith(_UTF8_BOM) else 0
                pending.append((line_no, offset + bom))
                offset += len(raw)
                yield raw[bom:].decode("utf-8", errors="replace")

        with _open_binary(self.path) as handle:
            for start_line, spec in self._parse_records(lines(handle)):
                while pending[0][0] < start_line:
                    pending.popleft()
                _, offset = pending.popleft()
                yield spec.scan_number, spec.native_id, _Record(offset=offset, line=start_line)

    def _id_index(self) -> IdIndex[_Record]:
        """Scan-number and native-id index, built on first use and rebuilt when the file changes."""
        stat = self.path.stat()
        stamp = (stat.st_mtime_ns, stat.st_size)
        if self._index is None or self._index_stamp != stamp:
            first_ids: dict[str, _Record] = {}

            def records() -> Iterator[tuple[int | None, str | None, _Record]]:
                for scan_number, native_id, record in self._walk_records():
                    if native_id is not None:
                        first_ids.setdefault(native_id, record)
                    yield scan_number, native_id, record

            self._index = build_id_index(records())
            self._first_ids = first_ids
            self._index_stamp = stamp
        return self._index

    def _read_record(self, record: _Record) -> MsnSpectrum:
        """Parse the one record that starts at ``record``."""
        with _open_binary(self.path) as handle:
            handle.seek(record.offset)
            lines = (raw.decode("utf-8", errors="replace") for raw in _iter_raw_lines(handle))
            for _, spec in self._parse_records(lines, first_line=record.line):
                return spec
        raise SpxtacularError(f"{self.path}:{record.line}: no record here; the file changed after it was indexed")

    def _read_checked(self, record: _Record, matches: Callable[[MsnSpectrum], bool]) -> MsnSpectrum | None:
        """Parse ``record`` and return it if it is still the spectrum the index says it is.

        The index is stamped with the file's size and mtime; an edit that keeps
        both (same-size rewrite within the mtime granularity) would otherwise
        return the wrong spectrum. ``None`` means stale: the caller rebuilds.
        """
        try:
            spec = self._read_record(record)
        except SpxtacularError:
            return None
        return spec if matches(spec) else None

    def get_by_native_id(self, native_id: str) -> MsnSpectrum:
        """Fetch a spectrum by its ``native_id`` (MGF ``TITLE``, MS2 ``I NativeID`` or ``scan=N``, MSP ``Name``).

        The first call parses the whole file once to build an index of record
        offsets; later calls seek straight to the record. The index is rebuilt
        if the file's size or modification time changes. Seeking in a gzipped
        file still decompresses everything before the record.

        Raises
        ------
        KeyError
            If no spectrum has this native id.
        SpxtacularError
            If several spectra share it.
        """
        if not isinstance(native_id, str):
            raise SpxtacularError(f"native_id must be a str, got {type(native_id).__name__} {native_id!r}")
        for _ in range(2):
            index = self._id_index()
            record = index.ids.get(native_id)
            if record is None:
                if native_id in index.duplicate_ids:
                    raise SpxtacularError(f"{self.path}: native id {native_id!r} is used by more than one spectrum")
                raise KeyError(f"no spectrum with native_id {native_id!r} in {self.path}")
            spec = self._read_checked(record, lambda s: s.native_id == native_id)
            if spec is not None:
                return spec
            self._index = None
        raise SpxtacularError(f"{self.path}: native id {native_id!r} moved while it was being read")

    def _get_first_by_native_id(self, native_id: str) -> MsnSpectrum:
        """Like :meth:`get_by_native_id`, but a native id shared by several spectra returns the first.

        This is what ``reader[native_id]`` does. ``get_by_native_id`` keeps raising for
        a shared id, because there the caller asked for the one spectrum with that id.
        """
        for _ in range(2):
            self._id_index()
            record = self._first_ids.get(native_id)
            if record is None:
                raise KeyError(f"no spectrum with native_id {native_id!r} in {self.path}")
            spec = self._read_checked(record, lambda s: s.native_id == native_id)
            if spec is not None:
                return spec
            self._index = None
        raise SpxtacularError(f"{self.path}: native id {native_id!r} moved while it was being read")

    def get_by_scan(self, scan_number: int, *, ms_level: int | None = None) -> MsnSpectrum:
        """Fetch a spectrum by its scan number (MGF ``SCANS``, MS2 ``S`` line).

        Indexed like :meth:`get_by_native_id`. Peak lists hold MS2 spectra only.

        Raises
        ------
        KeyError
            If no spectrum has this scan number, or ``ms_level`` is not 2.
        SpxtacularError
            If the file carries no scan numbers at all (MSP always; MGF without
            ``SCANS``: use :meth:`get_by_native_id`), or several spectra share
            this scan number.
        """
        scan_number = check_scan_number(scan_number)
        check_ms_level(ms_level)
        for _ in range(2):
            index = self._id_index()
            record = index.scans.get(scan_number)
            if record is None:
                if scan_number in index.duplicate_scans:
                    raise SpxtacularError(
                        f"{self.path}: scan number {scan_number} is shared by several spectra; "
                        "use get_by_native_id() instead"
                    )
                if not index.scans and not index.duplicate_scans:
                    raise SpxtacularError(
                        f"{self.path}: no spectrum in this file has a scan number; use get_by_native_id() instead"
                    )
                raise KeyError(f"no spectrum with scan number {scan_number} in {self.path}")
            if ms_level is not None and ms_level != 2:
                raise KeyError(f"scan {scan_number} is MS2, not MS{ms_level}")
            spec = self._read_checked(record, lambda s: s.scan_number == scan_number)
            if spec is not None:
                return spec
            self._index = None
        raise SpxtacularError(f"{self.path}: scan {scan_number} moved while it was being read")

    def get_by_sage_scannr(self, scannr: str | int) -> MsnSpectrum:
        """Fetch the spectrum a Sage ``scannr`` refers to.

        ``results.sage.tsv`` holds the MGF ``TITLE`` verbatim; Sage's ``.pin``
        output holds only the number from ``scan=N``. The value is tried as a
        native id and, if it is a bare integer, as a scan number too.

        Raises
        ------
        KeyError
            If nothing matches.
        SpxtacularError
            If a bare integer is one spectrum's native id and another's scan
            number, or as :meth:`get_by_native_id` and :meth:`get_by_scan`.
        """
        return by_sage_scannr(self, scannr)

    @property
    def ms1(self) -> PeakListLookup:
        """Always empty — peak lists carry no survey scans. Present so generic code works."""
        return PeakListLookup(self, ms_level=1)

    @property
    def ms2(self) -> PeakListLookup:
        """Every spectrum in the file — supports iteration and index/native-ID access."""
        return PeakListLookup(self, ms_level=2)


class MgfReader(_PeakListReader):
    """Read Mascot Generic Format (``.mgf``, optionally gzipped).

    Parsing is deliberately lenient: unknown ``KEY=VALUE`` headers, comment lines
    (``#;!/``), blank lines, and text outside ``BEGIN IONS``/``END IONS`` are all
    skipped. Structural damage — a stray ``END IONS``, a nested ``BEGIN IONS``, an
    unterminated block, an unparsable number — raises ``SpxtacularError`` naming the
    file and line number.

    ``PEPMASS``, ``CHARGE``, ``TITLE``, ``SCANS``, ``RTINSECONDS`` and the
    non-standard ``RTINMINUTES`` are mapped onto ``MsnSpectrum`` fields; see the
    Readers documentation for the table.

    The peak charge column
    ----------------------
    Of the third value on an ion line, Matrix Science says only: "The third value is
    fragment charge, which is optional." (*Data file format*, The Rules, rule 7,
    https://www.matrixscience.com/help/data_file_help.html). So a peak with no third
    value is a peak for which **no charge was given**, and this package stores that
    absence as ``-1`` in the ``charge`` array.

    Two consequences worth knowing before trusting a ``charge`` array from someone
    else's file:

    - A ``1-`` token also reads as ``-1``. That is what the signed token says taken at
      face value, and it is indistinguishable from "no charge given" once it is in the
      array, because this package uses the same ``-1`` for both. The format offers
      nothing to tell them apart: it never says whether this column may carry a sign.
    - spxtacular 0.5.0 through 0.9.5 *wrote* "no charge given" as ``1-``, so files from
      those versions are full of the ambiguous token. 0.10.0 fixed the writer, which now
      leaves the column out, as the format's "optional" intends.

    Separating "no charge given" from a charge of ``-1`` would change what
    :attr:`~spxtacular.core.Spectrum.charge` means, so it is not done here.
    """

    def _parse_records(self, lines: Iterable[str], *, first_line: int = 1) -> Iterator[tuple[int, MsnSpectrum]]:
        return _iter_mgf(lines, self.path, first_line=first_line)

    def _is_record_start(self, line: str) -> bool:
        return line.upper() == "BEGIN IONS"


class Ms2Reader(_PeakListReader):
    """Read the MS2 peak-list format (``.ms2``, optionally gzipped).

    ``H`` header lines and ``D`` analysis lines are skipped; ``S`` opens a scan,
    ``Z`` gives a candidate precursor charge (repeatable — the first is used),
    ``I`` carries info values, and everything else is an ion line. Structural
    damage raises ``SpxtacularError`` naming the file and line number.
    """

    def _parse_records(self, lines: Iterable[str], *, first_line: int = 1) -> Iterator[tuple[int, MsnSpectrum]]:
        return _iter_ms2(lines, self.path, first_line=first_line)

    def _is_record_start(self, line: str) -> bool:
        return line[:1].upper() == "S" and (len(line) == 1 or line[1].isspace())


class MspReader(_PeakListReader):
    """Read the MSP spectral-library format (``.msp``, optionally gzipped).

    Handles both dialects found in the wild: NIST/SpectraST peptide libraries
    (``Name: PEPTIDE/2``, metadata in ``Comment:`` ``Key=value`` pairs) and
    metabolomics exports from MoNA / GNPS / MS-DIAL (``PRECURSORMZ:``,
    ``IONMODE:``, …) — header keys are matched case-insensitively, ignoring
    spaces, underscores, and hyphens. Unknown headers (``Formula:``,
    ``SMILES:``, ``InChIKey:``, ``Synon:``…) and per-peak annotation columns
    are skipped: ``MsnSpectrum`` has no fields for them.

    Records are count-driven — ``Num Peaks: N`` ends the header and exactly
    ``N`` peaks must follow, so a count mismatch, a record with no ``Num
    Peaks`` line, or an unparsable number raises ``SpxtacularError`` naming the
    file and line number.
    """

    def _parse_records(self, lines: Iterable[str], *, first_line: int = 1) -> Iterator[tuple[int, MsnSpectrum]]:
        return _iter_msp(lines, self.path, first_line=first_line)

    def _is_record_start(self, line: str) -> bool:
        key, sep, _ = line.partition(":")
        return bool(sep) and _msp_key(key) == _MSP_NUM_PEAKS_KEY


# ---------------------------------------------------------------------------
# Writers
# ---------------------------------------------------------------------------


def _as_spectra(spectra: Iterable[Spectrum] | Spectrum) -> Iterable[Spectrum]:
    """Allow a lone spectrum where an iterable is expected."""
    if isinstance(spectra, Spectrum):
        return [spectra]
    return spectra


def _check_writable(spec: Spectrum, index: int, fmt: str) -> None:
    if spec.charge is not None and np.any(spec.charge == 0):
        raise SpxtacularError(
            f"cannot write neutral masses in spectrum {index} to {fmt}. "
            "Peak lists require m/z. Use JSON or NPZ to preserve neutral masses."
        )
    if spec.spectrum_type == SpectrumType.PROFILE:
        raise SpxtacularError(
            f"cannot write spectrum {index} to {fmt}: peak lists hold centroid data, not profile data. "
            "Call .centroid() first."
        )


def _one_line(value: object, field: str, index: int, fmt: str) -> str:
    """``value`` formatted as text, refusing line breaks: they would end the header line and the
    rest of the value would be read back as peaks or other fields."""
    text = f"{value}"
    if "\n" in text or "\r" in text:
        raise SpxtacularError(f"cannot write spectrum {index} to {fmt}: {field} {text!r} contains a line break")
    return text


def _meta(spec: Spectrum) -> MsnSpectrum | None:
    """The spectrum as an MsnSpectrum when it carries MS metadata, else ``None``."""
    return spec if isinstance(spec, MsnSpectrum) else None


def _first_precursor(spec: Spectrum) -> Precursor | None:
    msn = _meta(spec)
    if msn is None or not msn.precursors:
        return None
    return msn.precursors[0]


def _written_charge(spec: Spectrum) -> int | None:
    """Signed precursor charge to write.

    Neither format records polarity directly — the sign of the charge carries it.
    A negative-polarity spectrum whose precursor charge was recorded as positive
    is therefore written negative (and reads back negative).
    """
    prec = _first_precursor(spec)
    msn = _meta(spec)
    return signed_precursor_charge(
        prec.charge if prec is not None else None,
        msn.polarity if msn is not None else None,
    )


class _AnnotationFeed:
    """Hands out the ``annotations=`` entry of each spectrum, in step with the spectra."""

    def __init__(self, annotations: Iterable[Any] | None, fmt: str) -> None:
        self._fmt = fmt
        self._iter = None if annotations is None else iter(per_spectrum(annotations))

    def texts(self, spec: Spectrum, index: int) -> list[str | None] | None:
        if self._iter is None:
            return None
        try:
            entry = next(self._iter)
        except StopIteration:
            raise SpxtacularError(f"{self._fmt}: annotations has fewer entries than there are spectra") from None
        if entry is None:
            return None
        return peak_list_annotation_texts(entry, len(spec.mz), where=f"{self._fmt} spectrum {index}")

    def finish(self) -> None:
        if self._iter is not None and next(self._iter, _END) is not _END:
            raise SpxtacularError(f"{self._fmt}: annotations has more entries than there are spectra")


_END = object()


def write_mgf(
    spectra: Iterable[Spectrum] | Spectrum,
    path: str | Path,
    *,
    annotations: Iterable[Any] | None = None,
) -> Path:
    """Write spectra to a Mascot Generic Format file.

    Parameters
    ----------
    spectra:
        Spectra to write. A lone :class:`~spxtacular.core.Spectrum` is accepted.
        Metadata is taken from :class:`~spxtacular.core.MsnSpectrum` fields where
        present; a plain ``Spectrum`` writes a block of peaks and nothing else.
    path:
        Output path. A ``.gz`` suffix gzips the output.
    annotations:
        Optional mzPAF peak annotations, one entry per spectrum (``None`` for a
        spectrum without any). Each entry is either one item per peak (``None``,
        a string, a ``PafAnnotation`` or a sequence of those) or a list of
        :class:`~spxtacular.matching.MatchedFragment`. An annotated peak gets a
        quoted last column, ``mz intensity "b2/0.1,y3^2"``. Strings are written
        as given, not validated. Off by default: the output is unchanged.

    Returns
    -------
    Path
        The path written.

    Raises
    ------
    SpxtacularError
        If any spectrum is ``SpectrumType.PROFILE`` — peak lists are centroid data,
        or ``annotations`` does not line up with the spectra and their peaks.

    Notes
    -----
    ``mz`` and ``intensity`` are written at repr precision, so reading the file
    back reproduces them exactly. :class:`MgfReader` skips peak annotations.

    The peak charge column follows Matrix Science's "The third value is fragment
    charge, which is optional" (*Data file format*, The Rules, rule 7,
    https://www.matrixscience.com/help/data_file_help.html):

    - a charge of ``-1``, this package's "no charge given", writes **no third value**,
      which is how the format says nothing about a peak's charge;
    - a positive charge writes ``z+``;
    - a charge below ``-1`` writes ``{abs(z)}-``, so a value set by hand is not
      silently dropped;
    - a charge of ``0`` cannot be written at all: ``0`` means a decharged spectrum's
      neutral mass, and such a spectrum is refused with a ``SpxtacularError``.

    spxtacular 0.5.0 through 0.9.5 wrote ``1-`` for "no charge given", which a reader
    cannot distinguish from a singly charged negative fragment. 0.10.0 changed that to
    no token. Files written by the older versions keep the ambiguous token.
    """
    out = Path(path)
    feed = _AnnotationFeed(annotations, "MGF")
    with _open_text_write(out) as fh:
        for index, spec in enumerate(_as_spectra(spectra)):
            _check_writable(spec, index, "MGF")
            texts = feed.texts(spec, index)
            msn = _meta(spec)
            fh.write("BEGIN IONS\n")

            title = msn.native_id if msn is not None else None
            if title is None and msn is not None and msn.scan_number is not None:
                title = f"scan={msn.scan_number}"
            if title is not None:
                fh.write(f"TITLE={_one_line(title, 'native_id', index, 'MGF')}\n")

            # SCANS only for a real scan number: a position could collide with another
            # spectrum's scan number. TITLE above keeps the native id.
            if msn is not None and msn.scan_number is not None:
                fh.write(f"SCANS={msn.scan_number}\n")
            if msn is not None and msn.rt is not None:
                fh.write(f"RTINSECONDS={_fmt(msn.rt)}\n")

            prec = _first_precursor(spec)
            if prec is not None:
                # An intensity of 0.0 is what an absent one reads back as, so it
                # is left off rather than written out.
                if prec.intensity != 0.0:
                    fh.write(f"PEPMASS={_fmt(prec.precursor_mz)} {_fmt(prec.intensity)}\n")
                else:
                    fh.write(f"PEPMASS={_fmt(prec.precursor_mz)}\n")
            charge = _written_charge(spec)
            if charge is not None:
                fh.write(f"CHARGE={format_precursor_charge(charge)}\n")

            peak_charges = spec.charge
            for i in range(len(spec.mz)):
                line = f"{_fmt(spec.mz[i])} {_fmt(spec.intensity[i])}"
                if peak_charges is not None:
                    z = int(peak_charges[i])
                    # An assigned charge is magnitude plus ``+``, whatever the polarity,
                    # and the unassigned marker (-1) gets no token. A charge below -1 is
                    # outside this package's model (peak charges are positive magnitudes;
                    # see :class:`~spxtacular.ionization.IonizationModel`) but reaches here
                    # from a third-party negative-mode file, whose signed tokens the reader
                    # keeps, so it is written signed as it has always been: dropping it
                    # would make reading such a file and writing it back lose the charges.
                    if z > 0:
                        line += f" {z}+"
                    elif z < _UNASSIGNED_CHARGE:
                        line += f" {abs(z)}-"
                if texts is not None and texts[i] is not None:
                    line += f' "{texts[i]}"'
                fh.write(line + "\n")

            fh.write("END IONS\n\n")
        feed.finish()
    return out


def write_ms2(
    spectra: Iterable[Spectrum] | Spectrum,
    path: str | Path,
    *,
    ionization_model: IonizationModelLike | None = None,
) -> Path:
    """Write spectra to an MS2 peak-list file.

    Parameters
    ----------
    spectra:
        Spectra to write. A lone :class:`~spxtacular.core.Spectrum` is accepted.
    path:
        Output path. A ``.gz`` suffix gzips the output.
    ionization_model:
        Charge carrier of the precursor ions, used to turn the precursor m/z into
        the ``Z`` line mass. Defaults per spectrum to its recorded deconvolution
        provenance, then the sign of the written charge (``[M-H]-`` for a
        negative charge, ``[M+H]+`` otherwise). Pass ``"sodiated"``,
        ``"ammoniated"`` or a custom model for adduct precursors.

    Returns
    -------
    Path
        The path written.

    Raises
    ------
    SpxtacularError
        If any spectrum is ``SpectrumType.PROFILE`` — peak lists are centroid data.

    Notes
    -----
    ``S`` needs a scan number and a precursor m/z, which a plain ``Spectrum`` does
    not have: the 1-based position in the input stands in for the scan number and
    the precursor m/z is written as ``0.0``. The ``Z`` line's mass is the singly
    protonated ``[M+H]+`` mass: the neutral mass is recovered from the precursor
    m/z, the charge magnitude and the ionization model, then one proton is
    added, whatever the polarity or adduct. It is regenerated on write and
    ignored on read, so nothing depends on its precision.
    """
    out = Path(path)
    explicit_model = resolve_ionization_model(ionization_model) if ionization_model is not None else None
    with _open_text_write(out) as fh:
        fh.write(f"H\tCreationDate\t{datetime.now().isoformat(timespec='seconds')}\n")
        fh.write("H\tExtractor\tspxtacular\n")
        fh.write(f"H\tExtractorVersion\t{_spxtacular_version()}\n")

        for index, spec in enumerate(_as_spectra(spectra)):
            _check_writable(spec, index, "MS2")
            msn = _meta(spec)
            prec = _first_precursor(spec)

            scan = msn.scan_number if msn is not None and msn.scan_number is not None else index + 1
            precursor_mz = prec.precursor_mz if prec is not None else 0.0
            fh.write(f"S\t{scan}\t{scan}\t{_fmt(precursor_mz)}\n")
            if msn is not None and msn.native_id is not None and msn.native_id != f"scan={scan}":
                fh.write(f"I\tNativeID\t{_one_line(msn.native_id, 'native_id', index, 'MS2')}\n")

            if msn is not None and msn.rt is not None:
                fh.write(f"I\tRTime\t{_fmt(msn.rt / 60.0)}\n")
            if msn is not None and msn.injection_time is not None:
                fh.write(f"I\tIonInjectionTime\t{_fmt(msn.injection_time)}\n")
            if msn is not None and msn.total_ion_current is not None:
                fh.write(f"I\tTIC\t{_fmt(msn.total_ion_current)}\n")
            if msn is not None and msn.activation_type is not None:
                fh.write(f"I\tActivationType\t{_one_line(msn.activation_type, 'activation_type', index, 'MS2')}\n")
            if prec is not None and prec.intensity != 0.0:
                fh.write(f"I\tPrecursorInt\t{_fmt(prec.intensity)}\n")

            charge = _written_charge(spec)
            if charge is not None and prec is not None:
                model = _ms2_ionization_model(spec, charge, explicit_model)
                fh.write(f"Z\t{charge}\t{_fmt(_mh_mass(prec.precursor_mz, charge, model))}\n")

            for i in range(len(spec.mz)):
                fh.write(f"{_fmt(spec.mz[i])} {_fmt(spec.intensity[i])}\n")
    return out


def write_msp(
    spectra: Iterable[Spectrum] | Spectrum,
    path: str | Path,
    *,
    annotations: Iterable[Any] | None = None,
) -> Path:
    """Write spectra to an MSP spectral-library file.

    Parameters
    ----------
    spectra:
        Spectra to write. A lone :class:`~spxtacular.core.Spectrum` is accepted.
        Metadata is taken from :class:`~spxtacular.core.MsnSpectrum` fields where
        present; a plain ``Spectrum`` writes ``Num Peaks`` and the peaks alone.
    path:
        Output path. A ``.gz`` suffix gzips the output.
    annotations:
        Optional mzPAF peak annotations, one entry per spectrum (``None`` for a
        spectrum without any), in the same forms as :func:`write_mgf`. An
        annotated peak is written NIST-style, ``mz intensity "b2/0.1"``. Off by
        default: the output is unchanged.

    Returns
    -------
    Path
        The path written.

    Raises
    ------
    SpxtacularError
        If any spectrum is ``SpectrumType.PROFILE`` — peak lists are centroid data,
        or ``annotations`` does not line up with the spectra and their peaks.

    Notes
    -----
    ``mz`` and ``intensity`` are written at repr precision, so reading the file
    back reproduces them exactly. Polarity goes out as an explicit
    ``Ion_mode: P``/``N`` line (MSP's own field — unlike MGF/MS2, no charge-sign
    encoding is needed), and ``rt`` is written verbatim under
    ``RetentionTime:``; spxtacular's ``rt`` is seconds, but MSP has no unit
    convention, so no conversion is applied in either direction.
    """
    out = Path(path)
    feed = _AnnotationFeed(annotations, "MSP")
    with _open_text_write(out) as fh:
        for index, spec in enumerate(_as_spectra(spectra)):
            _check_writable(spec, index, "MSP")
            texts = feed.texts(spec, index)
            msn = _meta(spec)

            name = msn.native_id if msn is not None else None
            if name is None and msn is not None and msn.scan_number is not None:
                name = f"scan={msn.scan_number}"
            if name is not None:
                fh.write(f"Name: {_one_line(name, 'native_id', index, 'MSP')}\n")

            prec = _first_precursor(spec)
            if prec is not None:
                fh.write(f"PrecursorMZ: {_fmt(prec.precursor_mz)}\n")
                if prec.charge is not None:
                    fh.write(f"Charge: {int(prec.charge)}\n")
            if msn is not None and msn.polarity is not None:
                fh.write(f"Ion_mode: {'N' if msn.polarity == 'negative' else 'P'}\n")
            if msn is not None and msn.rt is not None:
                fh.write(f"RetentionTime: {_fmt(msn.rt)}\n")
            if msn is not None and msn.collision_energy is not None:
                fh.write(f"Collision_energy: {_fmt(msn.collision_energy)}\n")

            fh.write(f"Num Peaks: {len(spec.mz)}\n")
            for i in range(len(spec.mz)):
                if texts is not None and texts[i] is not None:
                    fh.write(f'{_fmt(spec.mz[i])} {_fmt(spec.intensity[i])} "{texts[i]}"\n')
                else:
                    fh.write(f"{_fmt(spec.mz[i])} {_fmt(spec.intensity[i])}\n")
            fh.write("\n")
        feed.finish()
    return out


def _ms2_ionization_model(spec: Spectrum, charge: int, explicit: IonizationModel | None) -> IonizationModel:
    """Charge carrier for a spectrum's ``Z`` line: explicit, then provenance, then charge sign."""
    if explicit is not None:
        charge_polarity = "negative" if charge < 0 else "positive"
        if explicit.polarity != charge_polarity:
            raise SpxtacularError(
                f"ionization model {explicit.name!r} has {explicit.polarity} polarity, "
                f"but the precursor charge {charge} is {charge_polarity}"
            )
        return explicit
    if spec.deconvolution is not None:
        return spec.deconvolution.ionization_model
    return DEPROTONATED if charge < 0 else PROTONATED


def _mh_mass(mz: float, charge: int, model: IonizationModel = PROTONATED) -> float:
    """Singly protonated ``[M+H]+`` mass implied by an m/z and charge — the ``Z`` line mass.

    The neutral mass is ``|z| * mz - |z| * carrier_mass``; the sign of ``charge``
    carries polarity only, which ``model`` already encodes.
    """
    z = abs(charge)
    if z == 0:
        return float(mz)
    neutral = z * float(mz) - z * model.carrier_mass
    return neutral + PROTON_MASS


def _spxtacular_version() -> str:
    # Imported lazily: spxtacular/__init__.py imports this module.
    from . import __version__

    return __version__
