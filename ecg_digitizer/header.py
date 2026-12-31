"""Read the measurements printed by the device.

Only the fields listed here are kept. Everything personal (name, ID, birth date,
exam date, comments, medication) or that identifies the clinic, manufacturer or
device is ignored on purpose.
"""
import re

# Spanish reports. "--" means the device couldn't measure the value.
FIELDS = {
    "heart_rate_bpm": r"\bFC:\s*(\S+)",
    "p_axis_deg": r"Eje P:\s*(\S+)",
    "qrs_axis_deg": r"Eje QRS:\s*(\S+)",
    "t_axis_deg": r"Eje T:\s*(\S+)",
    "rr_ms": r"\bRR:\s*(\S+)",
    "p_ms": r"(?<!Eje )\bP:\s*(\S+)",
    "pq_ms": r"\bPQ:\s*(\S+)",
    "qrs_ms": r"(?<!Eje )\bQRS:\s*(\S+)",
    "qt_ms": r"\bQT:\s*(\S+)",
    "qtc_ms": r"\bQTc:\s*(\S+)",
}


def read_header(text):
    text = text or ""
    header = {}
    for name, pattern in FIELDS.items():
        match = re.search(pattern, text)
        value = match[1] if match else ""
        header[name] = int(value) if re.fullmatch(r"-?\d+", value) else None
    # "Chest electrodes missing" is the only wording seen so far. Any other
    # mention is "unknown", which marks every lead as unusable.
    header["missing_electrodes"] = None
    if re.search(r"FALTAN? ELECTRODOS?", text, re.I):
        chest = re.search(r"FALTAN ELECTRODOS DE PECHO", text, re.I)
        header["missing_electrodes"] = "chest" if chest else "unknown"
    return header
