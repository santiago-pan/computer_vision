"""Find the heartbeats and measure rate, QRS width and QT. Not for diagnosis.

All usable leads are combined, because a beat that is small in one lead is
usually clear in another. Beats are described by shape and timing only.
"""
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks, peak_widths

from output import resample
from quality import baseline

RATE = 500                    # Hz, interpolated so that edges fall between samples
INDEPENDENT = ("I", "II", "V1", "V2", "V3", "V4", "V5", "V6")   # the rest derive from I and II
MIN_SCORE = 0.055             # samples: beats score 0.10 or more, T waves 0.03 or less
NOISE_SCORE = 1.5             # times the background, whose bumps reached 1.35 in noise tests
GENTLE_BEAT = 0.10            # score of the wide beats in the samples
WIDE = 1.5                    # times the typical width at half height
EARLY = 0.8                   # times the typical interval
QRS_EDGE = 0.05               # QRS ends where the slope falls to 5% of its peak,
QRS_NOISE = 3                 # or to 3 times its median level if that is higher,
QUIET = int(0.016 * RATE)     # and stays there for 16 ms
POSSIBLE_QRS_MS = (40, 300)   # anything else is a failed measurement
MAX_SPREAD_MS = 20            # how far an interval may move when one beat is left out
BEFORE, AFTER = int(0.3 * RATE), int(0.6 * RATE)   # window around a beat


def _combine(signals):
    """Size and steepness of the ECG over time, across all leads."""
    size = np.sqrt(np.mean(signals ** 2, axis=0))
    slope = np.sqrt(np.mean(np.gradient(signals, axis=1) ** 2, axis=0)) * RATE
    return size, slope


def find_beats(signals):
    """Sample numbers of the beats, their half-height widths in ms, and the score limit."""
    size, slope = (uniform_filter1d(s, 11) for s in _combine(signals))
    if size.max() == 0:
        return np.array([], int), np.array([]), MIN_SCORE
    peaks, _ = find_peaks(size, distance=int(0.2 * RATE), prominence=0.05 * size.max())
    if len(peaks) == 0:
        return peaks, np.array([]), MIN_SCORE
    near = int(0.08 * RATE)
    steep = np.array([slope[max(0, p - near):p + near].max() for p in peaks])
    # A beat is both tall and steep. A T wave can be tall, but it is never steep.
    full = np.percentile(size[peaks], 90) * np.percentile(steep, 90)
    score = size[peaks] * steep / full
    # Beats fill little of the time, so the medians show the background noise.
    limit = max(MIN_SCORE, NOISE_SCORE * np.sqrt(np.median(size) * np.median(slope) / full))
    beats = []
    for index in np.flatnonzero(score > limit):
        # Right after a beat, a much gentler bump is that beat's T wave.
        if (beats and peaks[index] - peaks[beats[-1]] < 0.36 * RATE
                and steep[index] < 0.5 * steep[beats[-1]]):
            continue
        beats.append(index)
    beats = peaks[beats]
    return beats, peak_widths(size, beats, rel_height=0.5)[0] * 1000 / RATE, limit


def flag_beats(beats, widths):
    """Mark wide and early beats: a list of flags per beat."""
    flags = [["wide"] if width > WIDE * np.median(widths) else [] for width in widths]
    regular = [b for b, f in zip(beats, flags) if not f]
    if len(regular) < 3:
        return flags
    typical = np.median(np.diff(regular))
    last = last_regular = None
    for beat, flag in zip(beats, flags):
        # A normal beat is timed from the last normal one. Otherwise the beat
        # after an extra one would look early too.
        reference = last if flag else last_regular
        if reference is not None and beat - reference < EARLY * typical:
            flag.append("early")
        last = beat
        if "wide" not in flag:
            last_regular = beat
    return flags


def average_beat(signals, beats):
    """Median of the given beats, per lead, with 0 mV just before the QRS."""
    whole = [b for b in beats if b >= BEFORE and b + AFTER <= signals.shape[1]]
    if len(whole) < 3:
        return None
    beat = np.median([signals[:, b - BEFORE:b + AFTER] for b in whole], axis=0)
    level = beat[:, BEFORE - int(0.08 * RATE):BEFORE - int(0.05 * RATE)]
    return beat - np.median(level, axis=1, keepdims=True)


def qrs_edges(beat):
    slope = uniform_filter1d(_combine(beat)[1], 5)
    near = int(0.1 * RATE)
    start = end = BEFORE - near + int(np.argmax(slope[BEFORE - near:BEFORE + near]))
    limit = max(QRS_EDGE * slope[start], QRS_NOISE * np.median(slope))
    while start > QUIET and slope[start - QUIET:start].max() > limit:
        start -= 1
    while end < len(slope) - QUIET - 1 and slope[end + 1:end + 1 + QUIET].max() > limit:
        end += 1
    return start, end


def t_wave_end(beat, qrs_end, interval):
    """Tangent method: where the T wave's steepest descent meets the baseline."""
    first = qrs_end + int(0.08 * RATE)
    last = min(beat.shape[1], BEFORE + int(0.65 * interval))
    if last - first < int(0.1 * RATE):
        return None
    ends = []
    for lead in uniform_filter1d(beat, 15, axis=1):
        part = lead[first:last]
        peak = int(np.argmax(np.abs(part)))
        # Skip leads where the T wave is lost in the noise.
        if abs(part[peak]) < 0.1 or peak > len(part) - 10:
            continue
        slope = np.gradient(part)[peak:] * np.sign(part[peak])
        steepest = int(np.argmin(slope))
        if slope[steepest] < 0:
            ends.append(first + peak + steepest
                        - abs(part[peak + steepest]) / slope[steepest])
    return float(np.median(ends)) if ends else None


def _intervals(signals, beats, rr):
    """(QRS, QT) in ms from the average of the given beats."""
    beat = average_beat(signals, beats)
    if beat is None:
        return None, None
    start, end = qrs_edges(beat)
    if not POSSIBLE_QRS_MS[0] <= (end - start) * 1000 / RATE <= POSSIBLE_QRS_MS[1]:
        return None, None
    t_end = t_wave_end(beat, end, rr)
    return ((end - start) * 1000 / RATE,
            None if t_end is None else (t_end - start) * 1000 / RATE)


def stable_intervals(signals, beats, rr):
    """QRS and QT, or None for one that depends too much on any single beat."""
    whole = _intervals(signals, beats, rr)
    others = [_intervals(signals, beats[:i] + beats[i + 1:], rr) for i in range(len(beats))]
    result = []
    for value, rest in zip(whole, zip(*others)):
        steady = None not in (value, *rest) and np.ptp(rest) <= MAX_SPREAD_MS
        result.append(round(float(value)) if steady else None)
    return result


def measure(recording, quality):
    """Measurements in ms and beats per minute. None means it couldn't be measured."""
    result = {"leads_used": [], "heart_rate_bpm": None, "mean_rr_ms": None,
              "typical_rr_ms": None, "qrs_ms": None, "qt_ms": None, "beats": [],
              "warnings": []}
    usable = [name for name in recording.leads if quality[name]["usable"]]
    names = [name for name in usable if name in INDEPENDENT] or usable
    if not names:
        return result
    result["leads_used"] = names

    _, leads = resample(recording, RATE)
    # Leave out the last original sample, which the export can draw as a jump.
    extra = int(np.ceil(RATE / recording.sample_rate)) + 1
    signals = np.array([leads[name][:-extra] for name in names])
    # Without this, slow drift tilts the average beat and stretches QRS and QT.
    signals = signals - np.array([baseline(s, RATE) for s in signals])

    beats, widths, limit = find_beats(signals)
    if limit > GENTLE_BEAT:
        result["warnings"].append("noisy: wide or small beats may be missed")
    flags = flag_beats(beats, widths)
    result["beats"] = [{"time_s": round(float(b / RATE), 3), "half_width_ms": round(float(w)), "flags": f}
                       for b, w, f in zip(beats, widths, flags)]
    regular = np.array([b for b, f in zip(beats, flags) if "wide" not in f])
    if len(regular) < 3:
        return result

    # The device averages from the first to the last normal beat, pauses included.
    intervals = np.diff(regular) * 1000 / RATE
    result["mean_rr_ms"] = round(float(intervals.mean()), 1)
    result["typical_rr_ms"] = round(float(np.median(intervals)), 1)
    result["heart_rate_bpm"] = round(60000 / float(intervals.mean()), 1)

    normal = [b for b, f in zip(beats, flags) if not f]
    result["qrs_ms"], result["qt_ms"] = stable_intervals(
        signals, normal, np.median(intervals) * RATE / 1000)
    return result
