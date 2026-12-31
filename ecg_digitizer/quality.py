"""Describe how trustworthy each lead is.

The limits were chosen by looking at two recordings, so treat "noisy" and
"drifting" as hints. Only "flat" and "electrodes missing" make a lead unusable.
"""
import numpy as np
from scipy.ndimage import median_filter

FLAT_MV = 0.02         # total range of a disconnected lead
NOISE_UV = 8           # sample-to-sample noise between beats
DRIFT_MV = 1.0         # baseline movement: 10 mm on paper at normal gain
CHEST = ("V1", "V2", "V3", "V4", "V5", "V6")


def baseline(signal, sample_rate):
    """The slow part of the signal: two median filters remove beats, then T waves."""
    for seconds in (0.2, 0.6):
        signal = median_filter(signal, int(seconds * sample_rate) | 1, mode="nearest")
    return signal


def check_lead(signal, sample_rate):
    signal = signal[:-1]   # the export can draw a false jump on the last sample
    # Second differences cancel slow waves. The median ignores the beats, and
    # the constants turn the result into a standard deviation.
    bend = np.diff(signal, 2)
    noise = 1.4826 * np.median(np.abs(bend - np.median(bend))) / np.sqrt(6)
    drift = np.ptp(baseline(signal, sample_rate))
    flags = []
    if np.ptp(signal) < FLAT_MV:
        flags.append("flat")
    if noise * 1000 > NOISE_UV:
        flags.append("noisy")
    if drift > DRIFT_MV:
        flags.append("drifting")
    return {"noise_uv": round(float(noise * 1000), 1), "drift_mv": round(float(drift), 2),
            "flags": flags}


def check_recording(recording):
    """{lead: {usable, flags, noise_uv, drift_mv}}"""
    missing = recording.header.get("missing_electrodes")
    report = {}
    for name, signal in recording.leads.items():
        result = check_lead(signal, recording.sample_rate)
        if missing == "unknown" or (missing == "chest" and name in CHEST):
            result["flags"].append("electrodes missing")
        usable = not {"flat", "electrodes missing"} & set(result["flags"])
        report[name] = {"usable": usable, **result}
    return report
