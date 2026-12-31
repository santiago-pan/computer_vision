"""Saved files, quality flags and overlays, on generated PDFs."""
import json

import numpy as np
import pytest
import wfdb

import fake_pdf
from errors import EcgError
from output import resample, save
from overlay import save_overlays
from quality import check_lead, check_recording
from vector import LEADS, read_pdf


@pytest.fixture(scope="module")
def pdf(tmp_path_factory):
    return fake_pdf.write(tmp_path_factory.mktemp("pdf") / "SECRETFILE.pdf",
                          fake_pdf.page(fake_pdf.signals()))


@pytest.fixture(scope="module")
def recording(pdf):
    return read_pdf(pdf)


def test_csv_and_wfdb_reload_unchanged(recording, tmp_path):
    save(recording, tmp_path / "ecg")
    truth = np.array(list(recording.leads.values())).T
    lines = (tmp_path / "ecg.csv").read_text().splitlines()
    assert lines[0] == "time_s," + ",".join(LEADS)
    assert np.abs(np.loadtxt(lines[1:], delimiter=",")[:, 1:] - truth).max() < 1e-4

    record = wfdb.rdrecord(str(tmp_path / "ecg"))
    assert record.sig_name == LEADS and set(record.units) == {"mV"}
    assert record.fs == pytest.approx(recording.sample_rate, abs=1e-6)
    assert np.abs(record.p_signal - truth).max() <= 0.00051   # half a 1 uV step


def test_resampled_copy_is_labelled_and_follows_the_lines(recording, tmp_path):
    save(recording, tmp_path / "ecg", resample_to=500)
    record = wfdb.rdrecord(str(tmp_path / "ecg_500hz_interpolated"))
    assert record.fs == 500 and any("Interpolated" in c for c in record.comments)
    time, leads = resample(recording, 500)
    assert time[-1] <= recording.time[-1]
    assert np.allclose(leads["II"], np.interp(time, recording.time, recording.leads["II"]))


def test_no_names_in_any_output(pdf, recording, tmp_path):
    save(recording, tmp_path / "ecg", resample_to=500)
    save_overlays(recording, pdf, tmp_path / "ecg", check_recording(recording))
    for path in tmp_path.iterdir():
        assert b"SECRET" not in path.read_bytes(), path.name


def test_rejects_unsafe_output_name(recording, tmp_path):
    with pytest.raises(EcgError, match="output name"):
        save(recording, tmp_path / "bad name")


def test_quality_flags():
    rate = 141.7
    time = np.arange(1418) / rate
    beats = sum(np.exp(-((time - c) / 0.02) ** 2) for c in np.arange(0.5, 10, 0.8))
    noise = np.random.default_rng(0).normal(0, 1, len(time))
    assert check_lead(beats, rate)["flags"] == []
    assert check_lead(beats * 0, rate)["flags"] == ["flat"]
    assert check_lead(beats + 0.15 * time, rate)["flags"] == ["drifting"]
    noisy = check_lead(beats + 0.02 * noise, rate)
    assert noisy["flags"] == ["noisy"] and noisy["noise_uv"] == pytest.approx(20, rel=0.15)


def test_last_sample_jump_is_ignored():
    signal = np.zeros(1418)
    signal[-1] = 0.5
    assert check_lead(signal, 141.7)["flags"] == ["flat"]


@pytest.mark.parametrize("message, unusable", [
    ("FALTAN ELECTRODOS DE PECHO", LEADS[6:]),
    ("FALTA ELECTRODO X", LEADS),   # wording not seen before: trust nothing
])
def test_missing_electrodes(tmp_path, message, unusable):
    page = fake_pdf.page(fake_pdf.signals(), header=fake_pdf.HEADER + [message])
    recording = read_pdf(fake_pdf.write(tmp_path / "a.pdf", page))
    report = check_recording(recording)
    assert [name for name, lead in report.items() if not lead["usable"]] == unusable
    save(recording, tmp_path / "ecg")
    saved = json.loads((tmp_path / "ecg_report.json").read_text())
    assert saved["leads"] == report
    assert "Unusable leads" in (tmp_path / "ecg.hea").read_text()
