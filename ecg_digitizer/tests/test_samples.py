"""Checks on the real recordings. Skipped when data/ is empty, as on GitHub."""
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pdfplumber
import pytest

from measure import measure
from output import save
from overlay import grid_image, trace_pixels
from quality import check_recording
from vector import LEADS, read_pdf

DATA = Path(__file__).parent.parent / "data"
A, B_SIX, B_TWELVE = "a.pdf", "b_6_leads.pdf", "b_12_leads.pdf"


@lru_cache
def load(name):
    if not (DATA / name).exists():
        pytest.skip("sample PDFs not available")
    return read_pdf(DATA / name)


@pytest.mark.parametrize("name", [A, B_SIX, B_TWELVE])
def test_all_leads_and_printed_rr(name):
    recording = load(name)
    assert list(recording.leads) == LEADS
    assert recording.limb_error_mv < 0.006
    assert recording.calibration.filter == "0.05-35 Hz, 50 Hz"
    measured = measure(recording, check_recording(recording))
    assert measured["mean_rr_ms"] == pytest.approx(recording.header["rr_ms"], abs=2)
    assert measured["heart_rate_bpm"] == pytest.approx(recording.header["heart_rate_bpm"], abs=1)
    odd = [(b["time_s"], b["flags"]) for b in measured["beats"] if b["flags"]]
    if name == A:
        assert odd == []
    else:
        assert [flags for _, flags in odd] == [["wide", "early"]] * 2
        assert [time for time, _ in odd] == pytest.approx([4.29, 8.25], abs=0.02)


def test_both_layouts_give_the_same_signal():
    six, twelve = load(B_SIX), load(B_TWELVE)
    for name in LEADS:
        assert np.abs(six.leads[name] - twelve.leads[name]).max() < 0.001, name
    assert six.header == twelve.header


def test_only_the_chest_leads_of_a_are_unusable():
    recording = load(A)
    assert np.abs(recording.leads["V5"]).max() < 0.001
    report = check_recording(recording)
    assert [n for n, lead in report.items() if not lead["usable"]] == LEADS[6:]
    assert all(lead["usable"] for lead in check_recording(load(B_TWELVE)).values())


@pytest.mark.parametrize("name", [A, B_SIX, B_TWELVE])
def test_signal_lands_on_the_printed_ink(name):
    """The page is drawn by a separate PDF engine, so this checks every step."""
    recording = load(name)
    images = {}
    for lead, place in recording.places.items():
        if place.page not in images:
            images[place.page] = np.array(grid_image(DATA / name, place.page, place.box).convert("L"))
        image = images[place.page]
        x, y = np.round(trace_pixels(recording, lead)).astype(int).T
        inside = (y >= 0) & (y < image.shape[0]) & (x < image.shape[1])
        assert np.mean(image[y[inside], x[inside]] < 110) > 0.99, lead


@pytest.mark.parametrize("name", [A, B_SIX, B_TWELVE])
def test_nothing_identifying_is_saved(name, tmp_path):
    """No word from the PDF's text or metadata may appear in the saved files."""
    recording = load(name)
    save(recording, tmp_path / "x", resample_to=500,
         measurements=measure(recording, check_recording(recording)))
    with pdfplumber.open(DATA / name) as pdf:
        source = " ".join([p.extract_text() for p in pdf.pages] + [str(v) for v in pdf.metadata.values()])
    words = {w.lower() for w in re.findall(r"[^\W\d_]{4,}|\d+[.:]\d+[.:]\d+|\d{6,}\w*", source)}
    assert len(words) > 20
    saved = " ".join(p.read_text().lower() for p in tmp_path.iterdir() if p.suffix != ".dat")
    assert [w for w in words if re.search(rf"(?<!\w){re.escape(w)}(?!\w)", saved)] == []
