"""Save a recording as CSV, WFDB and a JSON report.

Files hold signals and measurements only. Nothing that identifies the patient,
clinic, manufacturer or device is written, and the source file name isn't either.
"""
import json
import re
from pathlib import Path

import numpy as np
import wfdb

from errors import EcgError
from quality import check_recording

WFDB_GAIN = 1000   # steps per mV: 1 uV, the resolution of the PDFs


def resample(recording, rate):
    """Signals at another rate, read off the straight lines drawn in the PDF."""
    old = recording.time
    new = np.arange(int(old[-1] * rate + 1e-6) + 1) / rate
    return new, {name: np.interp(new, old, s) for name, s in recording.leads.items()}


def _save_csv(path, time, leads):
    np.savetxt(path, np.column_stack([time, *leads.values()]), delimiter=",", comments="",
               fmt=["%.5f"] + ["%.4f"] * len(leads), header=",".join(["time_s", *leads]))


def _save_wfdb(path, rate, leads, comments):
    signals = np.column_stack(list(leads.values()))
    if np.abs(signals).max() * WFDB_GAIN > 32000:
        raise EcgError("voltages are too large for the WFDB file")
    count = len(leads)
    wfdb.wrsamp(path.name, fs=rate, units=["mV"] * count, sig_name=list(leads),
                d_signal=np.round(signals * WFDB_GAIN).astype(np.int16), fmt=["16"] * count,
                adc_gain=[WFDB_GAIN] * count, baseline=[0] * count,
                comments=comments, write_dir=str(path.parent))


def report(recording, measurements=None):
    calibration = recording.calibration
    return {
        "sample_rate_hz": round(recording.sample_rate, 4),
        "samples": len(recording.time),
        "paper_speed_mm_s": calibration.speed,
        "gain_mm_mv": calibration.gain,
        "filter": calibration.filter,
        "limb_error_uv": (None if recording.limb_error_mv is None
                          else round(recording.limb_error_mv * 1000, 1)),
        "printed_by_device": recording.header,
        "measured": measurements,
        "leads": check_recording(recording),
        "warnings": recording.warnings,
    }


def save(recording, prefix, resample_to=None, measurements=None):
    """Write <prefix>.csv, .hea, .dat and _report.json. Returns the paths."""
    prefix = Path(prefix)
    if not re.fullmatch(r"[A-Za-z0-9_-]+", prefix.name):
        raise EcgError("use only letters, digits, - and _ in the output name")
    prefix.parent.mkdir(parents=True, exist_ok=True)
    details = report(recording, measurements)
    unusable = [name for name, lead in details["leads"].items() if not lead["usable"]]
    comments = ["Digitized from a PDF. Not for diagnosis."]
    if unusable:
        comments.append(f"Unusable leads: {', '.join(unusable)}")

    outputs = [(prefix, recording.sample_rate, recording.time, recording.leads, comments)]
    if resample_to:
        time, leads = resample(recording, resample_to)
        note = f"Interpolated from {recording.sample_rate:.1f} Hz; adds no detail."
        outputs.append((prefix.with_name(f"{prefix.name}_{resample_to}hz_interpolated"),
                        resample_to, time, leads, comments + [note]))
    paths = []
    for path, rate, time, leads, notes in outputs:
        _save_csv(path.with_name(path.name + ".csv"), time, leads)
        _save_wfdb(path, rate, leads, notes)
        paths += [path.with_name(path.name + end) for end in (".csv", ".hea", ".dat")]
    paths.append(prefix.with_name(prefix.name + "_report.json"))
    paths[-1].write_text(json.dumps(details, indent=2) + "\n")
    return paths
