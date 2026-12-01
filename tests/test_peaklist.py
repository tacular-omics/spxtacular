"""Tests for the MGF / MS2 peak-list readers and writers (src/spxtacular/peaklist.py)."""

from __future__ import annotations

import gzip
import io

import numpy as np
import pytest
from tacular.constants import PROTON_MASS
from tacular.types import Polarity

from spxtacular import (
    SODIATED,
    MgfReader,
    Ms2Reader,
    MsnSpectrum,
    MspReader,
    Precursor,
    Reader,
    Spectrum,
    SpectrumType,
    write_mgf,
    write_ms2,
    write_msp,
)
from spxtacular.errors import SpxtacularError
from spxtacular.peaklist import _iter_raw_lines

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_spectrum(
    *,
    scan: int | None = 1,
    mz: list[float] | None = None,
    intensity: list[float] | None = None,
    precursor_mz: float | None = 445.1234567,
    precursor_intensity: float = 0.0,
    charge: int | None = 2,
    rt: float | None = 601.5,
    native_id: str | None = None,
    polarity: Polarity | None = None,
) -> MsnSpectrum:
    """An MS2 spectrum with the metadata both peak-list formats can carry."""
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
    return MsnSpectrum(
        mz=np.array(mz if mz is not None else [110.0715, 200.123456789, 1004.5]),
        intensity=np.array(intensity if intensity is not None else [1234.5, 9.87e5, 42.0]),
        spectrum_type=SpectrumType.CENTROID,
        ms_level=2,
        scan_number=scan,
        native_id=native_id,
        rt=rt,
        polarity=polarity,
        precursors=precursors,
    )


def precursor(spec: MsnSpectrum) -> Precursor:
    """First precursor of a spectrum, asserting it has one (keeps the type checker happy)."""
    assert spec.precursors is not None
    return spec.precursors[0]


def write_text(path, text: str):
    """Write fixture content, dedenting the leading newline of a triple-quoted block."""
    path.write_text(text.lstrip("\n"), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Round trips
# ---------------------------------------------------------------------------


def test_mgf_round_trip_preserves_peaks_and_metadata(tmp_path):
    spectra = [
        make_spectrum(scan=101, native_id="scan 101, run A"),
        make_spectrum(scan=102, precursor_mz=812.4001, charge=3, rt=612.25, mz=[300.5], intensity=[7.0]),
    ]
    path = write_mgf(spectra, tmp_path / "out.mgf")
    assert path == tmp_path / "out.mgf"

    read = list(MgfReader(path))
    assert len(read) == 2

    for original, restored in zip(spectra, read, strict=True):
        np.testing.assert_array_equal(restored.mz, original.mz)
        np.testing.assert_array_equal(restored.intensity, original.intensity)
        assert restored.ms_level == 2
        assert restored.spectrum_type == SpectrumType.CENTROID
        assert restored.scan_number == original.scan_number
        assert restored.rt == original.rt
        assert restored.precursors is not None
        assert precursor(restored).precursor_mz == precursor(original).precursor_mz
        assert precursor(restored).charge == precursor(original).charge

    # TITLE falls back to scan=N when the spectrum has no native_id.
    assert read[0].native_id == "scan 101, run A"
    assert read[1].native_id == "scan=102"


def test_mgf_round_trip_precursor_intensity(tmp_path):
    spec = make_spectrum(precursor_intensity=6.25e4)
    path = write_mgf([spec], tmp_path / "out.mgf")
    assert "PEPMASS=445.1234567 62500.0" in path.read_text()
    restored = next(iter(MgfReader(path)))
    assert precursor(restored).intensity == 6.25e4


def test_mgf_round_trip_per_peak_charges(tmp_path):
    spec = MsnSpectrum(
        mz=np.array([100.0, 200.0]),
        intensity=np.array([5.0, 6.0]),
        charge=np.array([1, 2], dtype=np.int32),
        spectrum_type=SpectrumType.CENTROID,
        ms_level=2,
    )
    path = write_mgf([spec], tmp_path / "out.mgf")
    assert "100.0 5.0 1+" in path.read_text()
    restored = next(iter(MgfReader(path)))
    np.testing.assert_array_equal(restored.charge, np.array([1, 2], dtype=np.int32))
    # An explicit CENTROID type is honoured — a charge array does not promote it.
    assert restored.spectrum_type == SpectrumType.CENTROID


def test_ms2_round_trip_preserves_peaks_and_metadata(tmp_path):
    spectra = [make_spectrum(scan=7), make_spectrum(scan=9, charge=1, mz=[500.0], intensity=[1.0])]
    path = write_ms2(spectra, tmp_path / "out.ms2")

    read = list(Ms2Reader(path))
    assert len(read) == 2
    for original, restored in zip(spectra, read, strict=True):
        np.testing.assert_array_equal(restored.mz, original.mz)
        np.testing.assert_array_equal(restored.intensity, original.intensity)
        assert restored.ms_level == 2
        assert restored.spectrum_type == SpectrumType.CENTROID
        assert restored.scan_number == original.scan_number
        assert restored.native_id == f"scan={original.scan_number}"
        # rt goes out as minutes, so it returns to within floating-point noise.
        assert restored.rt == pytest.approx(original.rt)
        assert precursor(restored).precursor_mz == precursor(original).precursor_mz
        assert precursor(restored).charge == precursor(original).charge


def test_spectra_without_scan_number_use_position_and_keep_native_id(tmp_path):
    """mzML ids such as Bruker frame= carry no unique scan number."""
    native_ids = ["merged=1015 frame=1016 scanStart=655 scanEnd=679", "merged=1020 frame=1021"]
    spectra = [make_spectrum(scan=None, native_id=native_id) for native_id in native_ids]

    mgf = write_mgf(spectra, tmp_path / "out.mgf")
    text = mgf.read_text()
    assert "SCANS=" not in text
    assert f"TITLE={native_ids[0]}\n" in text
    read = list(MgfReader(mgf))
    assert [s.scan_number for s in read] == [None, None]
    assert [s.native_id for s in read] == native_ids

    ms2 = write_ms2(spectra, tmp_path / "out.ms2")
    assert f"I\tNativeID\t{native_ids[1]}\n" in ms2.read_text()
    read = list(Ms2Reader(ms2))
    assert [s.scan_number for s in read] == [1, 2]
    assert [s.native_id for s in read] == native_ids


def test_mgf_scans_only_for_real_scan_numbers(tmp_path):
    """A position must not stand in for SCANS: it can collide with a real scan number."""
    spectra = [
        make_spectrum(scan=2),
        make_spectrum(scan=None, native_id="merged=1015 frame=1016"),
        Spectrum(mz=np.array([100.0]), intensity=np.array([1.0])),
    ]
    mgf = write_mgf(spectra, tmp_path / "mixed.mgf")
    assert mgf.read_text().count("SCANS=") == 1
    assert [s.scan_number for s in MgfReader(mgf)] == [2, None, None]


def test_ms2_round_trip_optional_info_values(tmp_path):
    spec = make_spectrum(precursor_intensity=1.5e5)
    spec.injection_time = 25.4
    spec.total_ion_current = 9.9e6
    spec.activation_type = "HCD"
    path = write_ms2([spec], tmp_path / "out.ms2")

    restored = next(iter(Ms2Reader(path)))
    assert restored.injection_time == 25.4
    assert restored.total_ion_current == 9.9e6
    assert restored.activation_type == "HCD"
    assert precursor(restored).intensity == 1.5e5


@pytest.mark.parametrize(
    ("writer", "reader_cls", "name"), [(write_mgf, MgfReader, "out.mgf.gz"), (write_ms2, Ms2Reader, "out.ms2.gz")]
)
def test_gzip_round_trip(tmp_path, writer, reader_cls, name):
    spectra = [make_spectrum(scan=3), make_spectrum(scan=4)]
    path = writer(spectra, tmp_path / name)

    # Really gzipped, not just named that way.
    assert path.read_bytes()[:2] == b"\x1f\x8b"
    with gzip.open(path, "rt") as fh:
        assert fh.read()

    read = list(reader_cls(path))
    assert len(read) == 2
    np.testing.assert_array_equal(read[0].mz, spectra[0].mz)
    assert read[1].scan_number == 4


def test_gzip_detected_by_magic_bytes_not_suffix(tmp_path):
    plain = write_mgf([make_spectrum()], tmp_path / "plain.mgf")
    disguised = tmp_path / "disguised.mgf"
    with gzip.open(disguised, "wt") as fh:
        fh.write(plain.read_text())

    assert len(list(MgfReader(disguised))) == 1


def test_single_spectrum_accepted_without_a_list(tmp_path):
    path = write_mgf(make_spectrum(), tmp_path / "one.mgf")
    assert len(list(MgfReader(path))) == 1


def test_plain_spectrum_writes_without_metadata(tmp_path):
    spec = Spectrum(mz=np.array([100.0]), intensity=np.array([1.0]))
    mgf = write_mgf([spec], tmp_path / "plain.mgf")
    restored = next(iter(MgfReader(mgf)))
    assert restored.precursors is None
    assert restored.scan_number is None
    np.testing.assert_array_equal(restored.mz, spec.mz)

    ms2 = write_ms2([spec], tmp_path / "plain.ms2")
    restored = next(iter(Ms2Reader(ms2)))
    # An S line needs both: the position stands in for the scan, 0.0 for the m/z.
    assert restored.scan_number == 1
    assert precursor(restored).precursor_mz == 0.0


# ---------------------------------------------------------------------------
# Lenient parsing
# ---------------------------------------------------------------------------


def test_mgf_lenient_parsing(tmp_path):
    path = write_text(
        tmp_path / "lenient.mgf",
        """
# a comment
; another one
! and another
/ and one more
SEARCH=MIS
COM=global header outside any block

BEGIN IONS
TITLE=weird title with = signs and spaces
PEPMASS=445.1234 8000.0
CHARGE=2+ and 3+
RTINMINUTES=10.5
SCANS=1024-1030
USER01=whatever the vendor felt like
NEWMOD=nonsense

110.0715 1234.5
200.5,900.0
END IONS
""",
    )
    (spec,) = list(MgfReader(path))

    assert spec.native_id == "weird title with = signs and spaces"
    assert precursor(spec).precursor_mz == 445.1234
    assert precursor(spec).intensity == 8000.0
    # Multi-charge values collapse to the first state.
    assert precursor(spec).charge == 2
    assert spec.rt == pytest.approx(630.0)  # RTINMINUTES converted to seconds
    assert spec.scan_number == 1024  # scan ranges collapse to the first scan
    np.testing.assert_array_equal(spec.mz, np.array([110.0715, 200.5]))
    np.testing.assert_array_equal(spec.intensity, np.array([1234.5, 900.0]))


def test_mgf_rtinseconds_wins_over_rtinminutes(tmp_path):
    path = write_text(
        tmp_path / "rt.mgf",
        """
BEGIN IONS
PEPMASS=400.0
RTINSECONDS=120.0
RTINMINUTES=99.0
100.0 1.0
END IONS
""",
    )
    (spec,) = list(MgfReader(path))
    assert spec.rt == 120.0


def test_mgf_unassigned_peak_charge_writes_no_token(tmp_path):
    spec = MsnSpectrum(
        mz=np.array([100.0, 200.0, 300.0, 400.0]),
        intensity=np.array([10.0, 20.0, 30.0, 40.0]),
        charge=np.array([1, 2, -1, -1], dtype=np.int32),
        spectrum_type=SpectrumType.CENTROID,
        ms_level=2,
        precursors=[Precursor(precursor_mz=500.0, intensity=1.0, charge=2)],
    )
    path = write_mgf([spec], tmp_path / "mixed.mgf")
    lines = path.read_text().splitlines()
    assert "CHARGE=2+" in lines
    assert lines[lines.index("CHARGE=2+") + 1 :][:4] == ["100.0 10.0 1+", "200.0 20.0 2+", "300.0 30.0", "400.0 40.0"]
    restored = next(iter(MgfReader(path)))
    np.testing.assert_array_equal(restored.charge, np.array([1, 2, -1, -1], dtype=np.int32))


@pytest.mark.parametrize("precursor_charge", [2, -2])
def test_mgf_peak_charge_column_is_magnitude_in_both_polarities(tmp_path, precursor_charge):
    spec = MsnSpectrum(
        mz=np.array([100.0, 200.0]),
        intensity=np.array([1.0, 2.0]),
        charge=np.array([1, 2], dtype=np.int32),
        spectrum_type=SpectrumType.CENTROID,
        ms_level=2,
        precursors=[Precursor(precursor_mz=500.0, intensity=1.0, charge=precursor_charge)],
    )
    path = write_mgf([spec], tmp_path / "out.mgf")
    text = path.read_text()
    assert "100.0 1.0 1+" in text
    assert "200.0 2.0 2+" in text
    restored = next(iter(MgfReader(path)))
    np.testing.assert_array_equal(restored.charge, np.array([1, 2], dtype=np.int32))


def test_mgf_partly_charged_block_keeps_array(tmp_path):
    path = write_text(
        tmp_path / "partial.mgf",
        """
BEGIN IONS
PEPMASS=400.0
100.0 1.0 1+
200.0 2.0
300.0 3.0 2+
END IONS
BEGIN IONS
PEPMASS=400.0
100.0 1.0
200.0 2.0
END IONS
""",
    )
    partial, bare = list(MgfReader(path))
    np.testing.assert_array_equal(partial.charge, np.array([1, -1, 2], dtype=np.int32))
    assert bare.charge is None


def test_mgf_negative_mode_peak_charges_survive_a_round_trip(tmp_path):
    """A third-party negative-mode file read and written out keeps its peak charges.

    Its signed tokens are read as written, so a charge below ``-1`` arrives even though
    this package's own arrays hold positive magnitudes and ``-1``. Writing it must put
    that charge back, or reading such a file and writing it again loses the whole array
    (every token gone leaves the block with ``charge = None``).
    """
    path = write_text(
        tmp_path / "negmode.mgf",
        """
BEGIN IONS
TITLE=neg
PEPMASS=500.0
CHARGE=2-
100.0 1.0 1-
200.0 2.0 2-
300.0 3.0 1-
END IONS
""",
    )
    read = next(iter(MgfReader(path)))
    np.testing.assert_array_equal(read.charge, np.array([-1, -2, -1], dtype=np.int32))
    assert read.polarity == "negative"

    again = next(iter(MgfReader(write_mgf([read], tmp_path / "rewritten.mgf"))))
    np.testing.assert_array_equal(again.charge, np.array([-1, -2, -1], dtype=np.int32))


def test_mgf_charge_below_minus_one_is_written_signed(tmp_path):
    """The tokens themselves: nothing for ``-1``, a signed token for ``-2``."""
    spec = MsnSpectrum(
        mz=np.array([100.0, 200.0, 300.0]),
        intensity=np.array([1.0, 2.0, 3.0]),
        charge=np.array([-1, -2, 3], dtype=np.int32),
        spectrum_type=SpectrumType.CENTROID,
        ms_level=2,
        precursors=[Precursor(precursor_mz=500.0, intensity=1.0, charge=-2)],
    )
    path = write_mgf([spec], tmp_path / "signed.mgf")
    ions = [line for line in path.read_text().splitlines() if line[:1].isdigit()]
    assert ions == ["100.0 1.0", "200.0 2.0 2-", "300.0 3.0 3+"]


def test_mgf_zero_peak_charge_token_reads_as_unassigned(tmp_path):
    """A ``0`` token is unassigned, not a neutral mass, so the array can be written back.

    ``write_mgf`` refuses any peak charge of 0 (0 is a decharged spectrum's neutral
    masses), so reading a converter's ``0`` through would give a spectrum this package
    cannot write out again.
    """
    path = write_text(
        tmp_path / "zero.mgf",
        """
BEGIN IONS
PEPMASS=400.0
100.0 1.0 0+
200.0 2.0
300.0 3.0 2+
400.0 4.0 0
END IONS
""",
    )
    spec = next(iter(MgfReader(path)))
    np.testing.assert_array_equal(spec.charge, np.array([-1, -1, 2, -1], dtype=np.int32))
    assert not spec.is_decharged

    # Writable, and the one assigned charge is what comes back.
    again = next(iter(MgfReader(write_mgf([spec], tmp_path / "zero-out.mgf"))))
    np.testing.assert_array_equal(again.charge, np.array([-1, -1, 2, -1], dtype=np.int32))


def test_mgf_comma_and_charge_column_variants(tmp_path):
    path = write_text(
        tmp_path / "variants.mgf",
        """
BEGIN IONS
PEPMASS=400.0
CHARGE=2+,3+
100.0 1.0 1+
200.0 2.0 +1
END IONS
""",
    )
    (spec,) = list(MgfReader(path))
    assert precursor(spec).charge == 2
    np.testing.assert_array_equal(spec.charge, np.array([1, 1], dtype=np.int32))


def test_ms2_lenient_parsing(tmp_path):
    path = write_text(
        tmp_path / "lenient.ms2",
        """
H	CreationDate	2020-01-01
H	Extractor	RawConverter
# comment line
S	1024	1024	445.1234
I	RTime	10.5
I	IonInjectionTime	13.5
I	TIC	123456.0
I	ActivationType	ETD
I	NumberOfPeaks
D	Charge	nonsense
Z	2	889.2394
Z	3	1333.35
110.0715 1234.5
200.5 900.0
""",
    )
    (spec,) = list(Ms2Reader(path))

    assert spec.scan_number == 1024
    assert precursor(spec).precursor_mz == 445.1234
    # Several Z lines: the first charge state wins, the rest do not crash the parse.
    assert precursor(spec).charge == 2
    assert spec.rt == pytest.approx(630.0)  # RTime is minutes
    assert spec.injection_time == 13.5
    assert spec.total_ion_current == 123456.0
    assert spec.activation_type == "ETD"
    np.testing.assert_array_equal(spec.mz, np.array([110.0715, 200.5]))


@pytest.mark.parametrize("value", ["F1:2478", "scan=2478", "controller:1 scan:2478"])
def test_mgf_scans_accepts_prefixed_identifiers(tmp_path, value):
    path = write_text(
        tmp_path / "prefixed-scan.mgf",
        f"BEGIN IONS\nSCANS={value}\n100 10\nEND IONS\n",
    )

    (spec,) = list(MgfReader(path))

    assert spec.scan_number == 2478


def test_ms2_rettime_alias(tmp_path):
    path = write_text(
        tmp_path / "rettime.ms2",
        """
S	1	1	400.0
I	RetTime	2.0
100.0 1.0
""",
    )
    (spec,) = list(Ms2Reader(path))
    assert spec.rt == pytest.approx(120.0)


# ---------------------------------------------------------------------------
# Polarity / charge signs
# ---------------------------------------------------------------------------


def test_mgf_negative_charge_sign_sets_polarity(tmp_path):
    path = write_text(
        tmp_path / "neg.mgf",
        """
BEGIN IONS
PEPMASS=400.0
CHARGE=3-
100.0 1.0
END IONS
""",
    )
    (spec,) = list(MgfReader(path))
    assert precursor(spec).charge == -3
    assert spec.polarity == "negative"


def test_mgf_writes_negative_sign_from_polarity(tmp_path):
    spec = make_spectrum(charge=2, polarity="negative")
    path = write_mgf([spec], tmp_path / "neg.mgf")
    assert "CHARGE=2-" in path.read_text()

    restored = next(iter(MgfReader(path)))
    assert precursor(restored).charge == -2
    assert restored.polarity == "negative"


def test_mgf_writes_negative_sign_from_negative_charge(tmp_path):
    spec = make_spectrum(charge=-2)
    path = write_mgf([spec], tmp_path / "neg.mgf")
    assert "CHARGE=2-" in path.read_text()
    assert precursor(next(iter(MgfReader(path)))).charge == -2


def test_ms2_negative_charge_round_trip(tmp_path):
    spec = make_spectrum(charge=2, polarity="negative")
    path = write_ms2([spec], tmp_path / "neg.ms2")
    assert "\nZ\t-2\t" in path.read_text()

    restored = next(iter(Ms2Reader(path)))
    assert precursor(restored).charge == -2
    assert restored.polarity == "negative"


def test_positive_charge_has_positive_polarity(tmp_path):
    path = write_mgf([make_spectrum(charge=2)], tmp_path / "pos.mgf")
    assert "CHARGE=2+" in path.read_text()
    assert next(iter(MgfReader(path))).polarity == "positive"


# ---------------------------------------------------------------------------
# Empty spectra
# ---------------------------------------------------------------------------


def test_mgf_empty_block_yields_empty_spectrum(tmp_path):
    path = write_text(
        tmp_path / "empty.mgf",
        """
BEGIN IONS
TITLE=nothing here
PEPMASS=400.0
END IONS
""",
    )
    (spec,) = list(MgfReader(path))
    assert len(spec) == 0
    assert spec.mz.dtype == np.float64
    assert spec.charge is None
    assert precursor(spec).precursor_mz == 400.0


def test_ms2_empty_scan_yields_empty_spectrum(tmp_path):
    path = write_text(
        tmp_path / "empty.ms2",
        """
S	1	1	400.0
Z	2	799.0
S	2	2	500.0
Z	2	999.0
100.0 1.0
""",
    )
    first, second = list(Ms2Reader(path))
    assert len(first) == 0
    assert precursor(first).precursor_mz == 400.0
    assert len(second) == 1


def test_empty_file_yields_no_spectra(tmp_path):
    mgf = write_text(tmp_path / "empty.mgf", "\n")
    ms2 = write_text(tmp_path / "empty.ms2", "\n")
    assert list(MgfReader(mgf)) == []
    assert list(Ms2Reader(ms2)) == []
    assert len(MgfReader(mgf)) == 0
    assert len(Ms2Reader(ms2)) == 0


def test_writing_an_empty_spectrum_round_trips(tmp_path):
    spec = make_spectrum(mz=[], intensity=[])
    mgf = write_mgf([spec], tmp_path / "e.mgf")
    ms2 = write_ms2([spec], tmp_path / "e.ms2")
    assert len(next(iter(MgfReader(mgf)))) == 0
    assert len(next(iter(Ms2Reader(ms2)))) == 0


# ---------------------------------------------------------------------------
# Malformed input
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("content", "line", "message"),
    [
        ("BEGIN IONS\nPEPMASS=400.0\n100.0 1.0\n", 1, "unterminated"),
        ("END IONS\n", 1, "without a matching"),
        ("BEGIN IONS\nPEPMASS=400.0\nBEGIN IONS\n", 3, "inside the spectrum block"),
        ("BEGIN IONS\nPEPMASS=400.0\n100.0 abc\nEND IONS\n", 3, "peak intensity"),
        ("BEGIN IONS\nPEPMASS=400.0\n100.0\nEND IONS\n", 3, "expected 'mz intensity'"),
        ("BEGIN IONS\nPEPMASS=not-a-number\n100.0 1.0\nEND IONS\n", 2, "PEPMASS m/z"),
        ("BEGIN IONS\nCHARGE=two\nPEPMASS=400.0\n100.0 1.0\nEND IONS\n", 2, "charge"),
        ("BEGIN IONS\nPEPMASS=400.0\n100.0 1.0 zz\nEND IONS\n", 3, "charge"),
    ],
)
def test_mgf_malformed_input_names_the_line(tmp_path, content, line, message):
    path = write_text(tmp_path / "bad.mgf", content)
    with pytest.raises(ValueError, match=message) as excinfo:
        list(MgfReader(path))
    assert f"bad.mgf:{line}:" in str(excinfo.value)


@pytest.mark.parametrize(
    ("content", "line", "message"),
    [
        ("100.0 1.0\n", 1, "before any 'S' scan line"),
        ("S\t1\t1\n", 1, "expected 'S <first_scan>"),
        ("S\t1\t1\tnope\n", 1, "precursor m/z"),
        ("S\t1\t1\t400.0\nZ\n", 2, "expected 'Z <charge> <mass>'"),
        ("S\t1\t1\t400.0\nZ\ttwo\t900.0\n", 2, "charge"),
        ("S\t1\t1\t400.0\n100.0 oops\n", 2, "peak intensity"),
        ("S\t1\t1\t400.0\nI\tRTime\tsoon\n", 2, "RTime"),
    ],
)
def test_ms2_malformed_input_names_the_line(tmp_path, content, line, message):
    path = write_text(tmp_path / "bad.ms2", content)
    with pytest.raises(ValueError, match=message) as excinfo:
        list(Ms2Reader(path))
    assert f"bad.ms2:{line}:" in str(excinfo.value)


def test_missing_file_raises_on_open(tmp_path):
    with pytest.raises(FileNotFoundError, match="no such file"):
        MgfReader(tmp_path / "nope.mgf").open()
    with pytest.raises(FileNotFoundError):
        list(Ms2Reader(tmp_path / "nope.ms2"))


# ---------------------------------------------------------------------------
# Profile rejection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("writer", [write_mgf, write_ms2])
def test_profile_spectra_are_rejected(tmp_path, writer):
    profile = Spectrum(
        mz=np.array([100.0, 100.1]),
        intensity=np.array([1.0, 2.0]),
        spectrum_type=SpectrumType.PROFILE,
    )
    with pytest.raises(ValueError, match="peak lists hold centroid data"):
        writer([make_spectrum(), profile], tmp_path / "out.txt")


# ---------------------------------------------------------------------------
# Reader interface
# ---------------------------------------------------------------------------


def test_reader_interface_len_index_and_lookups(tmp_path):
    spectra = [make_spectrum(scan=1, native_id="first"), make_spectrum(scan=2, native_id="second")]
    path = write_mgf(spectra, tmp_path / "out.mgf")

    with MgfReader(path) as reader:
        assert len(reader) == 2
        assert reader[0].native_id == "first"
        assert reader["second"].scan_number == 2
        assert [s.scan_number for s in reader.ms2] == [1, 2]
        assert list(reader.ms1) == []  # peak lists carry no MS1
        assert reader.ms2[1].native_id == "second"
        assert next(iter(reader.ms2)).native_id == "first"

        with pytest.raises(IndexError, match="out of range"):
            reader[5]
        with pytest.raises(IndexError, match="negative indices"):
            reader[-1]
        with pytest.raises(KeyError, match="native_id"):
            reader["missing"]


_NATIVE_ID_FORMATS = [(write_mgf, MgfReader, ".mgf"), (write_ms2, Ms2Reader, ".ms2"), (write_msp, MspReader, ".msp")]


def _same_spectrum(a: MsnSpectrum, b: MsnSpectrum) -> bool:
    return a.native_id == b.native_id and np.array_equal(a.mz, b.mz) and np.array_equal(a.intensity, b.intensity)


@pytest.mark.parametrize(("writer", "reader_cls", "suffix"), _NATIVE_ID_FORMATS)
def test_getitem_native_id_matches_get_by_native_id(tmp_path, writer, reader_cls, suffix):
    spectra = [
        make_spectrum(scan=i, native_id=f"id{i}", mz=[100.0 + i, 200.0 + i], intensity=[10.0 + i, 20.0 + i])
        for i in range(1, 6)
    ]
    reader = reader_cls(writer(spectra, tmp_path / f"out{suffix}"))
    for spec in spectra:
        expected = reader.get_by_native_id(spec.native_id)
        assert _same_spectrum(reader[spec.native_id], expected)
        assert _same_spectrum(reader.ms2[spec.native_id], expected)


@pytest.mark.parametrize(("writer", "reader_cls", "suffix"), _NATIVE_ID_FORMATS)
def test_getitem_native_id_does_not_reread_the_file(tmp_path, monkeypatch, writer, reader_cls, suffix):
    spectra = [make_spectrum(scan=i, native_id=f"id{i}") for i in range(1, 4)]
    reader = reader_cls(writer(spectra, tmp_path / f"out{suffix}"))
    assert reader._index is None
    assert reader["id1"].native_id == "id1"
    assert reader._index is not None  # the first lookup built the index

    def fail(*args, **kwargs):
        raise AssertionError("the file was walked again")

    monkeypatch.setattr(reader, "_walk_records", fail)
    monkeypatch.setattr(reader, "_iter_spectra", fail)
    assert reader["id3"].native_id == "id3"
    assert reader.ms2["id2"].native_id == "id2"


@pytest.mark.parametrize(("writer", "reader_cls", "suffix"), _NATIVE_ID_FORMATS)
def test_getitem_native_id_returns_first_of_duplicates(tmp_path, writer, reader_cls, suffix):
    spectra = [
        make_spectrum(scan=1, native_id="other"),
        make_spectrum(scan=2, native_id="dup", mz=[100.0, 200.0], intensity=[1.0, 2.0]),
        make_spectrum(scan=3, native_id="dup", mz=[300.0, 400.0], intensity=[3.0, 4.0]),
    ]
    reader = reader_cls(writer(spectra, tmp_path / f"out{suffix}"))
    for lookup in (reader, reader.ms2):
        first = lookup["dup"]
        assert first.mz.tolist() == [100.0, 200.0]
        assert lookup["dup"].mz.tolist() == [100.0, 200.0]  # again, now from the cached index
    with pytest.raises(SpxtacularError, match="more than one"):
        reader.get_by_native_id("dup")
    assert reader["other"].native_id == "other"
    with pytest.raises(KeyError, match="native_id"):
        reader["missing"]


def test_getitem_native_id_after_the_file_changes(tmp_path):
    path = write_mgf([make_spectrum(scan=1, native_id="a")], tmp_path / "out.mgf")
    reader = MgfReader(path)
    assert reader["a"].native_id == "a"
    write_mgf([make_spectrum(scan=1, native_id="b"), make_spectrum(scan=2, native_id="a")], path)
    assert reader["a"].scan_number == 2
    assert reader["b"].scan_number == 1


# Bare carriage returns (classic Mac line endings), alone and after a first record that ends
# its lines with "\n". The iterator reads both with universal newlines; the index must too.
_BARE_CR_BODIES = {
    ".mgf": (
        "".join(f"BEGIN IONS\nTITLE={n}\nPEPMASS=500.0\n{100.0 + i} 10.0\nEND IONS\n" for i, n in enumerate("abc"))
    ),
    ".ms2": "".join(
        f"S\t{i + 1}\t{i + 1}\t500.0\nI\tNativeID\t{n}\nZ\t2\t999.0\n{100.0 + i} 10.0\n" for i, n in enumerate("abc")
    ),
    ".msp": "".join(
        f"Name: {n}\nMW: 999.0\nComment: Parent=500.0\nNum Peaks: 1\n{100.0 + i} 10.0\n\n" for i, n in enumerate("abc")
    ),
}
_BARE_CR_READERS = [(MgfReader, ".mgf"), (Ms2Reader, ".ms2"), (MspReader, ".msp")]


@pytest.mark.parametrize(("reader_cls", "suffix"), _BARE_CR_READERS)
@pytest.mark.parametrize("ending", ["\r", "\r\n", "\n"])
def test_get_by_native_id_reads_every_line_ending(tmp_path, reader_cls, suffix, ending):
    path = tmp_path / f"endings{suffix}"
    path.write_bytes(_BARE_CR_BODIES[suffix].replace("\n", ending).encode())

    reader = reader_cls(path)
    assert [s.native_id for s in reader] == ["a", "b", "c"]
    for i, native_id in enumerate("abc"):
        spec = reader.get_by_native_id(native_id)
        assert spec.native_id == native_id
        assert spec.mz.tolist() == [100.0 + i]
        assert _same_spectrum(reader[native_id], spec)
    with pytest.raises(KeyError, match="native_id"):
        reader.get_by_native_id("missing")


_UTF8_BOM = b"\xef\xbb\xbf"


@pytest.mark.parametrize(("reader_cls", "suffix"), _BARE_CR_READERS)
@pytest.mark.parametrize("gzipped", [False, True])
def test_utf8_byte_order_mark_is_skipped(tmp_path, reader_cls, suffix, gzipped):
    # #134: a BOM before the first record must not hide the record start, and the
    # native-id index must still seek to the right byte for every record.
    body = _UTF8_BOM + _BARE_CR_BODIES[suffix].encode()
    path = tmp_path / f"bom{suffix}"
    path.write_bytes(gzip.compress(body) if gzipped else body)

    reader = reader_cls(path)
    assert [s.native_id for s in reader] == ["a", "b", "c"]
    assert len(reader) == 3
    for i, native_id in enumerate("abc"):
        spec = reader.get_by_native_id(native_id)
        assert spec.native_id == native_id
        assert spec.mz.tolist() == [100.0 + i]
    assert reader._index is not None
    lines_per_record = _BARE_CR_BODIES[suffix].count("\n") // 3
    assert [record.line for record in reader._index.ids.values()] == [1 + lines_per_record * i for i in range(3)]


def test_mgf_utf8_byte_order_mark_issue_example(tmp_path):
    # The exact file from #134.
    path = tmp_path / "bom.mgf"
    path.write_bytes(_UTF8_BOM + b"BEGIN IONS\nTITLE=a\nPEPMASS=500.0\n100.0 10.0\nEND IONS\n")

    reader = MgfReader(path)
    assert len(list(reader)) == 1
    assert reader.get_by_native_id("a").mz.tolist() == [100.0]


@pytest.mark.parametrize(("reader_cls", "suffix"), _BARE_CR_READERS)
def test_get_by_native_id_bare_cr_names_the_line_of_a_bad_record(tmp_path, reader_cls, suffix):
    # Line numbers come from the same line split, so a bare-CR file must count lines as the iterator does.
    path = tmp_path / f"cr{suffix}"
    path.write_bytes(_BARE_CR_BODIES[suffix].replace("\n", "\r").encode())
    reader = reader_cls(path)
    reader.get_by_native_id("a")
    lines_per_record = _BARE_CR_BODIES[suffix].count("\n") // 3
    assert reader._index is not None
    assert [record.line for record in reader._index.ids.values()] == [1 + lines_per_record * i for i in range(3)]


@pytest.mark.parametrize(("reader_cls", "suffix"), _BARE_CR_READERS)
def test_get_by_native_id_mixed_line_endings(tmp_path, reader_cls, suffix):
    first, sep, rest = _BARE_CR_BODIES[suffix].partition("\n" + _BARE_CR_BODIES[suffix].split("\n")[0])
    path = tmp_path / f"mixed{suffix}"
    path.write_bytes((first + sep.replace("\n", "\r\n", 1) + rest.replace("\n", "\r")).encode())

    reader = reader_cls(path)
    assert [s.native_id for s in reader] == ["a", "b", "c"]
    assert [reader.get_by_native_id(n).mz.tolist() for n in "abc"] == [[100.0], [101.0], [102.0]]


@pytest.mark.parametrize("chunk_size", [1, 2, 3, 5, 64])
@pytest.mark.parametrize(
    "data",
    [b"", b"a", b"a\n", b"a\r", b"a\r\n", b"\r\n\r\r\n\n", b"a\rb\r\nc\nd", b"a\x0bb\x0cc\x1cd\x85e\r"],
)
def test_iter_raw_lines_splits_like_universal_newlines(data, chunk_size):
    lines = list(_iter_raw_lines(io.BytesIO(data), chunk_size=chunk_size))
    assert b"".join(lines) == data  # nothing lost, so byte offsets add up
    text = io.TextIOWrapper(io.BytesIO(data), encoding="latin-1", newline=None)
    assert [line.decode("latin-1").rstrip("\r\n") for line in lines] == [line.rstrip("\n") for line in text]


def test_ms2_reader_len_counts_scans(tmp_path):
    path = write_ms2([make_spectrum(scan=1), make_spectrum(scan=2), make_spectrum(scan=3)], tmp_path / "out.ms2")
    with Ms2Reader(path) as reader:
        assert len(reader) == 3
        assert len(reader) == 3  # cached second call
        assert reader[2].scan_number == 3


def test_iteration_is_reentrant(tmp_path):
    path = write_mgf([make_spectrum(scan=1), make_spectrum(scan=2)], tmp_path / "out.mgf")
    reader = MgfReader(path)
    outer = [(a.scan_number, [b.scan_number for b in reader]) for a in reader]
    assert outer == [(1, [1, 2]), (2, [1, 2])]


# ---------------------------------------------------------------------------
# Reader auto-detect
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "writer", "expected"),
    [
        ("run.mgf", write_mgf, MgfReader),
        ("run.mgf.gz", write_mgf, MgfReader),
        ("run.ms2", write_ms2, Ms2Reader),
        ("run.ms2.gz", write_ms2, Ms2Reader),
    ],
)
def test_reader_autodetects_peak_lists(tmp_path, name, writer, expected):
    path = writer([make_spectrum(scan=11)], tmp_path / name)
    with Reader(path) as reader:
        assert isinstance(reader._reader, expected)
        specs = list(reader.ms2)
        assert [s.scan_number for s in specs] == [11]
        assert list(reader.ms1) == []


def test_reader_autodetect_is_case_insensitive(tmp_path):
    path = write_mgf([make_spectrum()], tmp_path / "RUN.MGF")
    with Reader(path) as reader:
        assert isinstance(reader._reader, MgfReader)


@pytest.mark.parametrize("name", ["missing.mzML", "missing.mgf.gz", "missing.d", "missing.raw"])
def test_reader_missing_path_raises_at_construction(tmp_path, name):
    with pytest.raises(FileNotFoundError, match="missing"):
        Reader(tmp_path / name)


def test_reader_rejects_unknown_extension(tmp_path):
    with pytest.raises(ValueError, match=r"\.mgf"):
        Reader(tmp_path / "run.txt")


# ---------------------------------------------------------------------------
# MS2 Z line mass: always [M+H]+, whatever the polarity or adduct
# ---------------------------------------------------------------------------

_NEUTRAL = 1000.0


def _z_line_mass(path) -> tuple[int, float]:
    line = next(line for line in path.read_text().splitlines() if line.startswith("Z\t"))
    _, charge, mass = line.split("\t")
    return int(charge), float(mass)


def test_ms2_z_line_mass_positive_protonated(tmp_path):
    spec = make_spectrum(precursor_mz=(_NEUTRAL + 2 * PROTON_MASS) / 2, charge=2)
    charge, mass = _z_line_mass(write_ms2([spec], tmp_path / "pos.ms2"))
    assert charge == 2
    assert mass == pytest.approx(_NEUTRAL + PROTON_MASS, abs=1e-9)


@pytest.mark.parametrize(("charge", "polarity"), [(-2, None), (2, "negative")])
def test_ms2_z_line_mass_negative_deprotonated(tmp_path, charge, polarity):
    spec = make_spectrum(precursor_mz=(_NEUTRAL - 2 * PROTON_MASS) / 2, charge=charge, polarity=polarity)
    written_charge, mass = _z_line_mass(write_ms2([spec], tmp_path / "neg.ms2"))
    assert written_charge == -2
    # 1001.007, not the 996.978 a protonated-positive assumption gives.
    assert mass == pytest.approx(_NEUTRAL + PROTON_MASS, abs=1e-9)


def test_ms2_z_line_mass_sodiated(tmp_path):
    spec = make_spectrum(precursor_mz=float(SODIATED.ion_mz(_NEUTRAL, 2)), charge=2)
    _, mass = _z_line_mass(write_ms2([spec], tmp_path / "na.ms2", ionization_model="sodiated"))
    assert mass == pytest.approx(_NEUTRAL + PROTON_MASS, abs=1e-9)


def test_ms2_z_line_explicit_model_polarity_mismatch_raises(tmp_path):
    spec = make_spectrum(precursor_mz=500.0, charge=-2)
    with pytest.raises(SpxtacularError, match="polarity"):
        write_ms2([spec], tmp_path / "neg.ms2", ionization_model="protonated")
