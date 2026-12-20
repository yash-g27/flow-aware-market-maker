"""Estimate volatilities, customer accuracies and the flow horizon from the training sessions.

    python scripts/calibrate.py --train 1-6
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from flowmm.generator.session import read_session
from flowmm.strategy.calibration import calibrate
from flowmm.universe import Universe


def session_range(text: str) -> list[int]:
    out = []
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        out += list(range(int(lo), int(hi or lo) + 1))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--train", default="1-6", help="training sessions, e.g. 1-6 or 1,3,5")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    data = Path(args.data)
    universe = Universe.load(data / "universe.json")
    sessions = [read_session(data / "sessions" / f"session_{i:03d}") for i in session_range(args.train)]
    cal = calibrate(universe, sessions)
    cal.save(args.out or data / "calibration.json")
    print(f"horizon {cal.horizon} intervals")
    for c, x in cal.accuracy.items():
        print(f"  {c}: accuracy {x:.3f} over {cal.samples[c]} RFQs")


if __name__ == "__main__":
    main()
