"""The image route, on drawn pages whose signal is known. No sample PDFs needed."""
import cv2
import numpy as np
import pytest

import damage
import evaluate
import raster_classic
from errors import EcgError
from fake_pdf import signals
from vector import LEADS, Calibration, Place, Recording

MM = 8          # pixels per millimetre
ROWS = 6
RATE = 141.73


def drawn_page(seed=0, spacing=22, grid=True, thickness=2):
    """An image of six leads on pink paper, and the Recording it shows."""
    leads = {n: v for n, v in list(signals(seed=seed).items())[6:]}
    height, width = (spacing * ROWS + 10) * MM, 270 * MM
    sheet = np.full((height, width, 3), 255, np.uint8)
    if grid:
        for n in range(max(height, width) // MM + 1):
            colour = (120, 120, 255) if n % 10 == 0 else (175, 175, 255) if n % 5 == 0 else (215, 215, 255)
            wide = 2 if n % 5 == 0 else 1
            cv2.line(sheet, (n * MM, 0), (n * MM, height), colour, wide)
            cv2.line(sheet, (0, n * MM), (width, n * MM), colour, wide)
    places = {}
    for row, (name, signal) in enumerate(leads.items()):
        zero = (spacing * (row + 0.7) + 3) * MM
        x = 10 * MM + np.arange(len(signal)) / RATE * 25 * MM
        points = np.stack([x, zero - signal * 10 * MM], axis=1)
        cv2.polylines(sheet, [np.round(points * 16).astype(np.int32)], False, (0, 0, 0), thickness, cv2.LINE_AA, 4)
        places[name] = Place(0, x[0], zero, (0, 0, width, height))
    edge = 60
    sheet = cv2.copyMakeBorder(sheet, edge, edge, edge, edge, cv2.BORDER_CONSTANT, value=(255,) * 3)
    calibration = Calibration(mm=MM, speed=25, gain=10, filter=None)
    recording = Recording(leads=leads, sample_rate=RATE, calibration=calibration, header={}, places=places,
                          limb_error_mv=0, warnings=[])
    return sheet, recording


def result(image, recording):
    return evaluate.summary(evaluate.score_page(recording, 0, raster_classic.digitize(image, ROWS)))


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("change", [lambda i: i, damage.rotate, damage.blur, damage.jpeg, damage.shadow,
                                    damage.perspective, damage.photo],
                         ids=["clean", "rotated", "blurred", "jpeg", "shadow", "perspective", "photo"])
def test_traces_that_do_not_cross(seed, change):
    image, recording = drawn_page(seed)
    scores = result(change(image), recording)
    assert scores["found"] > 0.98
    assert scores["close"] > 0.95
    assert scores["snr_db"] > 12


@pytest.mark.parametrize("scale", [0.5, 1, 1.5])
def test_grid_spacing_at_any_resolution(scale):
    image, _ = drawn_page()
    image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    across, down = raster_classic.grid_spacing(raster_classic.straighten(image))
    assert across == pytest.approx(MM * scale, rel=0.01)
    assert down == pytest.approx(MM * scale, rel=0.01)


def test_page_without_a_grid_is_refused():
    image, _ = drawn_page(grid=False)
    with pytest.raises(EcgError):
        raster_classic.digitize(image, ROWS)


def test_too_many_rows_is_refused():
    image, _ = drawn_page()
    with pytest.raises(EcgError, match="separate traces"):
        raster_classic.digitize(image, ROWS + 4)


def exact(recording, change=lambda t, v: (t, v)):
    pairs = [change(recording.time.copy(), v.copy()) for v in recording.leads.values()]
    return evaluate.summary(evaluate.score_page(recording, 0, pairs))


def test_scorer_accepts_the_exact_signal_and_small_offsets():
    _, recording = drawn_page()
    assert exact(recording)["close"] == 1
    moved = exact(recording, lambda t, v: (t + 0.02, v + 0.3))
    assert moved["close"] > 0.99 and moved["rms_uv"] < 1


def test_scorer_penalises_wrong_answers():
    _, recording = drawn_page()
    half = exact(recording, lambda t, v: (t[:len(t) // 2], v[:len(t) // 2]))
    assert half["found"] == pytest.approx(0.5, abs=0.01) and half["close"] <= half["found"]

    def gap(t, v):
        v[300:600] = np.nan
        return t, v
    assert exact(recording, gap)["found"] == pytest.approx(1 - 300 / 1418, abs=0.01)
    assert exact(recording, gap)["snr_db"] < 15        # lost beats must cost something
    lost = exact(recording, lambda t, v: (t, v * np.nan))
    assert lost["found"] == lost["close"] == 0 and lost["snr_db"] == pytest.approx(0, abs=1.5)
    assert evaluate.flat_line(recording, 0, ROWS)["snr_db"] == pytest.approx(0, abs=0.5)
    assert exact(recording, lambda t, v: (t, -v))["snr_db"] < 0
    stretched = exact(recording, lambda t, v: (t * 1.05, v))
    assert stretched["snr_db"] < 6 and stretched["close"] < 0.95


def test_only_the_whole_page_may_start_late():
    _, recording = drawn_page()
    late = exact(recording, lambda t, v: (t + 0.2, v))
    assert late["close"] > 0.99 and late["rms_uv"] < 1
    pairs = [(recording.time + 0.3 * (n == 2), v) for n, v in enumerate(recording.leads.values())]
    scores = evaluate.score_page(recording, 0, pairs)
    assert scores["V3"]["snr_db"] < 1 and scores["V4"]["close"] > 0.99


def test_lead_order_matches_page_order():
    assert [n for n in LEADS if n.startswith("V")] == list(drawn_page()[1].leads)


def test_flat_lead_has_no_signal_to_noise():
    truth, seen = np.zeros(1418), np.ones(1418, bool)
    time = np.arange(1418) / RATE
    wiggle = 0.01 * np.sin(time)
    scores = evaluate.score(truth, RATE, time, wiggle, seen, ~seen)
    assert scores["snr_db"] is None and scores["close"] > 0.99


def saved_by_model(path, recording, rows=None, lines=None):
    """A results file like raster_modern.py writes, holding the exact signal."""
    signal = np.array(list(recording.leads.values()))
    wide = np.linspace(0, 1, 5000)
    exact_rows = np.array([np.interp(wide, np.linspace(0, 1, 1418), v) for v in signal])
    raw = np.full((ROWS, 2100), np.nan)
    raw[:, 50:2050] = 1                       # 2000 columns of 0.125 mm = 10 s
    np.savez(path, rows=exact_rows if rows is None else rows,
             lines=np.full((12, 5000), np.nan) if lines is None else lines,
             raw=raw, layout="precordial_6x1", mm_x=0.125, mm_y=0.125, error="")
    return exact_rows


def test_reads_model_results(tmp_path):
    _, recording = drawn_page()
    names = list(recording.leads)
    exact_rows = saved_by_model(tmp_path / "a.npz", recording)
    signals, note = evaluate.read_modern(tmp_path / "a.npz", names)
    assert signals[0][0][-1] == pytest.approx(10, abs=0.01) and "6 rows" in note
    assert evaluate.summary(evaluate.score_page(recording, 0, signals))["close"] > 0.99

    # With a row missing, only the names the model chose can be trusted.
    lines = np.full((12, 5000), np.nan)
    lines[LEADS.index("V2")] = exact_rows[1]
    saved_by_model(tmp_path / "b.npz", recording, rows=exact_rows[:5], lines=lines)
    signals, _ = evaluate.read_modern(tmp_path / "b.npz", names)
    found = {n: s["found"] for n, s in evaluate.score_page(recording, 0, signals).items()}
    assert found["V2"] > 0.99 and found["V1"] == found["V3"] == 0


def test_model_failure_is_reported(tmp_path):
    np.savez(tmp_path / "a.npz", error="ValueError: no lines")
    with pytest.raises(EcgError, match="no lines"):
        evaluate.read_modern(tmp_path / "a.npz", ["V1"])


def test_model_that_finds_almost_nothing(tmp_path):
    raw = np.full((1, 2000), 1.0)
    np.savez(tmp_path / "a.npz", rows=raw, raw=raw, lines=raw, layout="standard_12x1", mm_x=0.1, mm_y=0.1, error="")
    with pytest.raises(EcgError, match="1 of 6 traces"):
        evaluate.read_modern(tmp_path / "a.npz", list("ABCDEF"))


def test_set_length():
    [(time, _)] = evaluate.set_length([(np.linspace(0, 9.8, 50), np.zeros(50))], 10)
    assert time[0] == 0 and time[-1] == pytest.approx(10)
