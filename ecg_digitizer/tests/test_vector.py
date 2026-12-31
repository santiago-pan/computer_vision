"""Extraction tests on generated PDFs, where the right answer is known."""
from itertools import permutations

import numpy as np
import pytest

import fake_pdf
from errors import EcgError
from vector import LEADS, LIMB_TOLERANCE_MV, limb_error, read_pdf


def assert_same(recording, expected, tolerance=0.001):
    assert list(recording.leads) == [n for n in LEADS if n in expected]
    for name, signal in recording.leads.items():
        assert np.abs(signal - expected[name]).max() < tolerance, name


@pytest.mark.parametrize("speed, gain", [(25, 10), (50, 10), (25, 5), (50, 20)])
def test_recovers_known_signal(tmp_path, speed, gain):
    truth = fake_pdf.signals(speed)
    pdf = fake_pdf.write(tmp_path / "a.pdf", fake_pdf.page(truth, speed=speed, gain=gain))
    recording = read_pdf(pdf)
    assert_same(recording, truth)
    assert (recording.calibration.speed, recording.calibration.gain) == (speed, gain)
    assert recording.sample_rate == pytest.approx(speed * fake_pdf.MM / 0.5, rel=1e-3)


def test_crossing_and_hidden_peaks(tmp_path):
    truth = {name: signal * 3 for name, signal in fake_pdf.signals().items()}
    assert_same(read_pdf(fake_pdf.write(tmp_path / "a.pdf", fake_pdf.page(truth))), truth)


def test_joins_pages(tmp_path):
    truth = fake_pdf.signals()
    limb = {n: truth[n] for n in LEADS[:6]}
    chest = {n: truth[n] for n in LEADS[6:]}
    pdf = fake_pdf.write(tmp_path / "a.pdf", fake_pdf.page(limb, spacing=70), fake_pdf.page(chest, spacing=70))
    assert_same(read_pdf(pdf), truth)


def test_header_keeps_measurements_and_drops_names(tmp_path):
    header = read_pdf(fake_pdf.write(tmp_path / "a.pdf", fake_pdf.page(fake_pdf.signals()))).header
    assert header["heart_rate_bpm"] == 72 and header["qrs_axis_deg"] == -12
    assert header["p_ms"] == 100 and header["qrs_ms"] == 92 and header["qtc_ms"] == 410
    assert header["p_axis_deg"] is None
    assert "SECRETNAME" not in str(header)


def test_warns_about_missing_leads(tmp_path):
    truth = {n: s for n, s in fake_pdf.signals().items() if n in ("V1", "V2", "V5")}
    recording = read_pdf(fake_pdf.write(tmp_path / "a.pdf", fake_pdf.page(truth)))
    text = " ".join(recording.warnings)
    assert "missing leads: I," in text and "not cross-checked" in text


def test_limb_equations_catch_every_swap():
    leads = fake_pdf.signals()
    names = LEADS[:6]
    for order in permutations(names):
        error = limb_error(dict(zip(names, (leads[n] for n in order))))
        assert (error < LIMB_TOLERANCE_MV) == (list(order) == names), order


# Pages that must be refused rather than read wrongly.
@pytest.mark.parametrize("change, message", [
    (dict(labels={"I": "II", "II": "I"}), "contradict"),
    (dict(labels={"V1": "V2"}), "labels"),
    (dict(caption="5mm/mV,25mm/s"), "caption"),
    (dict(grid=False), "grid"),
    (dict(bars=False), "scale bars"),
])
def test_refuses_inconsistent_page(tmp_path, change, message):
    pdf = fake_pdf.write(tmp_path / "a.pdf", fake_pdf.page(fake_pdf.signals(), **change))
    with pytest.raises(EcgError, match=message):
        read_pdf(pdf)


def test_refuses_traces_that_swapped_places(tmp_path):
    truth = fake_pdf.signals()
    truth["V3"] = truth["V3"] - 2.0   # pushed below V4
    with pytest.raises(EcgError, match="which label"):
        read_pdf(fake_pdf.write(tmp_path / "a.pdf", fake_pdf.page(truth)))


def test_refuses_repeated_leads(tmp_path):
    page = fake_pdf.page(fake_pdf.signals())
    with pytest.raises(EcgError, match="page 2.*repeated"):
        read_pdf(fake_pdf.write(tmp_path / "a.pdf", page, page))


def test_refuses_scans_and_blank_pages(tmp_path):
    with pytest.raises(EcgError, match="scanned"):
        read_pdf(fake_pdf.write(tmp_path / "scan.pdf", "", image=True))
    with pytest.raises(EcgError, match="no ECG traces"):
        read_pdf(fake_pdf.write(tmp_path / "blank.pdf", ""))
