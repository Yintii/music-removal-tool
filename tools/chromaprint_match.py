#!/usr/bin/env python3
"""Chromaprint similarity check: bit-error rate between raw fingerprints.

Usage:
  chromaprint_match.py REFERENCE CANDIDATE [CANDIDATE ...] [-m 0.5] [--offset SECS]

  -m        minimum overlap as a fraction of the candidate length (default 0.5)
  --offset  also report BER at this alignment: reference time (s) corresponding
            to candidate time 0 (for our footage that is ~40.46 s)

For each candidate the script slides the candidate's fingerprint over the
reference's and reports the lowest bit-error rate (BER) at an alignment with
enough overlap. Guide: Chromaprint bits are biased, so UNRELATED audio sits
around 40-45 % (not 50 %). Same recording ~0-5 %; recognisable degraded
~15-30 %; near the unrelated baseline = no match.
"""
import argparse
import json
import subprocess
import sys


def fingerprint(path):
    try:
        out = subprocess.check_output(
            ["fpcalc", "-raw", "-json", "-length", "0", path],
            text=True, stderr=subprocess.DEVNULL,
        )
    except FileNotFoundError:
        sys.exit("fpcalc not found: install libchromaprint-tools")
    except subprocess.CalledProcessError as e:
        sys.exit(f"fpcalc failed on {path}: {e}")
    data = json.loads(out)
    frames = [int(v) & 0xFFFFFFFF for v in data["fingerprint"]]
    return frames, float(data.get("duration", 0.0))


def to_int(frames):
    v = 0
    for i, f in enumerate(frames):
        v |= f << (32 * i)
    return v


def ber_at(ri, ci, s, overlap):
    bits = 32 * overlap
    mask = (1 << bits) - 1
    diff = ((ri >> (32 * s)) ^ ci) & mask
    return diff.bit_count() / bits


def best_ber(ref, cand, min_overlap):
    n, m = len(ref), len(cand)
    if n == 0 or m == 0:
        return None
    ri, ci = to_int(ref), to_int(cand)
    best = (1.0, 0, 0)
    for s in range(0, n):
        overlap = min(m, n - s)
        if overlap < min_overlap:
            continue
        ber = ber_at(ri, ci, s, overlap)
        if ber < best[0]:
            best = (ber, s, overlap)
    return best


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("reference")
    ap.add_argument("candidates", nargs="+")
    ap.add_argument("-m", "--min-overlap", type=float, default=0.5)
    ap.add_argument("--offset", type=float, default=None)
    ap.add_argument("-h", "--help", action="store_true")
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        print(__doc__)
        return
    args = ap.parse_args()

    ref, ref_dur = fingerprint(args.reference)
    fps = len(ref) / ref_dur if ref_dur > 0 else 0.0
    print(f"reference: {args.reference}  ({len(ref)} frames, {ref_dur:.1f} s)\n")
    cols = f"{'candidate':<26} {'frames':>7} {'dur s':>7} {'BER %':>8} {'offset s':>9} {'overlap s':>10}"
    if args.offset is not None:
        cols += f" {'BER@given %':>12}"
    print(cols)

    ri_ref = to_int(ref)
    for path in args.candidates:
        cand, cand_dur = fingerprint(path)
        name = path.rsplit("/", 1)[-1]
        if not cand or not ref:
            print(f"{name:<26} {len(cand):>7} {cand_dur:>7.1f} {'no data':>8}")
            continue
        min_overlap = max(16, int(args.min_overlap * len(cand)))
        res = best_ber(ref, cand, min_overlap)
        if res is None:
            print(f"{name:<26} {len(cand):>7} {cand_dur:>7.1f} {'too short':>8}")
            continue
        ber, s, overlap = res
        off_s = s / fps if fps else 0.0
        ov_s = overlap / fps if fps else 0.0
        line = f"{name:<26} {len(cand):>7} {cand_dur:>7.1f} {100 * ber:>8.1f} {off_s:>9.1f} {ov_s:>10.1f}"
        if args.offset is not None:
            s0 = int(round(args.offset * fps))
            ov0 = min(len(cand), len(ref) - s0)
            if 0 <= s0 < len(ref) and ov0 > 0:
                b0 = ber_at(ri_ref, to_int(cand), s0, ov0)
                line += f" {100 * b0:>12.1f}"
            else:
                line += f" {'out of range':>12}"
        print(line)


if __name__ == "__main__":
    main()

