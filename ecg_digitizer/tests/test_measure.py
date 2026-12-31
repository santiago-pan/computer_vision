"""Beat finding and intervals on synthetic ECGs with known beats."""
from types import SimpleNamespace

import numpy as np
import pytest

from measure import measure
from quality import check_lead

RATE = 141.73
TIME = np.arange(1418) / RATE
NORMAL = np.arange(0.5, 9.5, 0.8)
SCALES = {"I": 0.8, "II": 1.0, "V1": -0.7, "V4": 1.2}


def ecg(beats=NORMAL, wide=(), t_height=0.25, noise=0.0, drift=0.0):
    """Triangular QRS 100 ms wide, then a T wave peaking 250 ms after R.

    The tangent to a Gaussian T wave meets zero two sigmas after its peak, so
    QT is 50 + 250 + 2 * 40 = 380 ms.
    """
    shape = np.zeros(len(TIME))
    for center in beats:
        shape += np.clip(1 - np.abs(TIME - center) / 0.05, 0, None)
        shape += t_height * np.exp(-((TIME - center - 0.25) / 0.04) ** 2 / 2)
    for center in wide:
        shape += 1.1 * np.exp(-((TIME - center) / 0.05) ** 2 / 2)
    rng = np.random.default_rng(3)
    leads = {name: scale * shape + rng.normal(0, 1, len(TIME)) * noise + drift * np.sin(TIME)
             for name, scale in SCALES.items()}
    return SimpleNamespace(leads=leads, sample_rate=RATE, time=TIME)


def run(recording, unusable=()):
    quality = {name: {"usable": name not in unusable and "flat" not in check_lead(s, RATE)["flags"]}
               for name, s in recording.leads.items()}
    return measure(recording, quality)


def times(result, flag=None):
    return [b["time_s"] for b in result["beats"] if flag is None or flag in b["flags"]]


@pytest.mark.parametrize("change", [{}, {"noise": 0.02}, {"drift": 0.8}, {"t_height": 0.6}])
def test_regular_rhythm(change):
    result = run(ecg(**change))
    assert times(result) == pytest.approx(NORMAL, abs=0.015)
    assert not times(result, "wide") and not times(result, "early")
    assert result["heart_rate_bpm"] == pytest.approx(75, abs=0.5)


def test_intervals():
    result = run(ecg())
    assert result["qrs_ms"] == pytest.approx(100, abs=12)
    assert result["qt_ms"] == pytest.approx(380, abs=15)


def test_wide_early_beat_with_pause():
    """The extra beat replaces a normal one, so a pause follows it."""
    beats = np.delete(NORMAL, 5)
    result = run(ecg(beats, wide=[NORMAL[4] + 0.5]))
    assert times(result, "wide") == times(result, "early") == pytest.approx([NORMAL[4] + 0.5], abs=0.02)
    assert len(result["beats"]) == len(NORMAL)
    assert result["mean_rr_ms"] == pytest.approx(880, abs=2)    # the pause counts, as on the device
    assert result["typical_rr_ms"] == pytest.approx(800, abs=5)


def test_beat_after_an_inserted_one_is_not_early():
    result = run(ecg(wide=[NORMAL[4] + 0.45]))
    assert times(result, "early") == pytest.approx([NORMAL[4] + 0.45], abs=0.02)


def test_early_narrow_beat():
    beats = NORMAL.copy()
    beats[5] -= 0.3
    result = run(ecg(beats))
    assert times(result, "early") == pytest.approx([beats[5]], abs=0.015)
    assert not times(result, "wide")


def test_unusable_leads_are_not_used():
    recording = ecg()
    recording.leads["V1"] = np.random.default_rng(0).normal(0, 1, len(TIME))
    result = run(recording, unusable=["V1"])
    assert result["leads_used"] == ["I", "II", "V4"]
    assert len(result["beats"]) == len(NORMAL)


def test_nothing_to_measure():
    empty = run(ecg(beats=[], t_height=0))
    assert empty["leads_used"] == [] and empty["heart_rate_bpm"] is None
    few = run(ecg(beats=[2.0, 5.0]))
    assert len(few["beats"]) == 2 and few["heart_rate_bpm"] is None and few["qrs_ms"] is None


@pytest.mark.parametrize("noise", [0.01, 0.06, 0.1])
def test_noise_adds_no_false_beats(noise):
    result = run(ecg(noise=noise))
    assert times(result) == pytest.approx(NORMAL, abs=0.03)
    assert result["heart_rate_bpm"] == pytest.approx(75, abs=1)
    assert bool(result["warnings"]) == (noise > 0.01)


def test_unstable_interval_is_withheld():
    """The T wave is lost in the noise, so its end can't be trusted."""
    assert run(ecg(t_height=0.03, noise=0.06))["qt_ms"] is None
