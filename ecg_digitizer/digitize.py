"""Turn an ECG PDF into calibrated digital signals.

    python digitize.py ecg.pdf              # show what was read
    python digitize.py ecg.pdf -o out/ecg   # also save CSV, WFDB, report and overlay
"""
import argparse
import sys

from pdfplumber.utils.exceptions import PdfminerException

from errors import EcgError
from measure import measure
from output import save
from overlay import save_overlays
from quality import check_recording
from vector import read_pdf


def describe(recording, quality):
    cal, header = recording.calibration, recording.header
    samples = len(recording.time)
    print(f"Leads     {', '.join(recording.leads)}")
    print(f"Signal    {samples} samples at {recording.sample_rate:.1f} Hz, "
          f"{(samples - 1) / recording.sample_rate:.2f} s")
    print(f"Scale     {cal.speed:g} mm/s, {cal.gain:g} mm/mV"
          + (f", filter {cal.filter}" if cal.filter else ""))
    if recording.limb_error_mv is not None:
        print(f"Check     limb leads agree within {recording.limb_error_mv * 1000:.1f} uV RMS")
    print("Printed   " + ", ".join(f"{k}={'--' if v is None else v}" for k, v in header.items()))
    for name, lead in quality.items():
        print(f"{name:<9} {'usable  ' if lead['usable'] else 'UNUSABLE'}  "
              f"noise {lead['noise_uv']:4.1f} uV, drift {lead['drift_mv']:.2f} mV"
              + (f"  [{', '.join(lead['flags'])}]" if lead["flags"] else ""))
    for warning in recording.warnings:
        print(f"Warning   {warning}")


def describe_beats(measured, header):
    beats = measured["beats"]
    print(f"Beats     {len(beats)} found in {', '.join(measured['leads_used']) or 'no lead'}")
    for beat in beats:
        if beat["flags"]:
            print(f"          {beat['time_s']:.2f} s: {', '.join(beat['flags'])}")
    for warning in measured["warnings"]:
        print(f"Warning   {warning}")
    print("          measured  printed")
    for label, ours, printed in (("Rate bpm", "heart_rate_bpm", "heart_rate_bpm"),
                                 ("RR ms", "mean_rr_ms", "rr_ms"),
                                 ("QRS ms", "qrs_ms", "qrs_ms"), ("QT ms", "qt_ms", "qt_ms")):
        row = ["--" if v is None else f"{v:.0f}" for v in (measured[ours], header.get(printed))]
        print(f"{label:<9} {row[0]:>8}  {row[1]:>7}")
    print("Not for diagnosis.")


def main():
    parser = argparse.ArgumentParser(description="Turn an ECG PDF into digital signals.")
    parser.add_argument("pdf")
    parser.add_argument("-o", "--output", metavar="PREFIX", help="save files starting with this path")
    parser.add_argument("--resample", type=int, metavar="HZ",
                        help="also save an interpolated copy, e.g. 500")
    args = parser.parse_args()
    if args.resample is not None and (args.resample <= 0 or not args.output):
        parser.error("--resample needs a positive rate and -o")
    try:
        recording = read_pdf(args.pdf)
        quality = check_recording(recording)
        measured = measure(recording, quality)
        describe(recording, quality)
        describe_beats(measured, recording.header)
        if args.output:
            paths = save(recording, args.output, args.resample, measured)
            paths += save_overlays(recording, args.pdf, args.output, quality)
            print("Saved     " + "\n          ".join(str(p) for p in paths))
    except (EcgError, OSError) as error:
        sys.exit(f"Error: {error}")
    except PdfminerException:
        sys.exit("Error: this file is not a readable PDF")


if __name__ == "__main__":
    main()
