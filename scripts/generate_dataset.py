"""Build the universe and a dataset of synthetic sessions.

    python scripts/generate_dataset.py --sessions 20 --intervals 200 --seed 2026
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from flowmm.generator.session import build_dataset
from flowmm.universe import generate_universe


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "data"))
    ap.add_argument("--sessions", type=int, default=20)
    ap.add_argument("--intervals", type=int, default=200)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--universe-seed", type=int, default=7)
    ap.add_argument("--preset", default="base", choices=["base", "wide", "calm"])
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    universe = generate_universe(args.universe_seed)
    universe.save(out / "universe.json")
    folders = build_dataset(universe, out / "sessions", args.sessions, args.intervals, args.seed, args.preset)
    print(f"wrote {len(folders)} sessions to {out / 'sessions'}")


if __name__ == "__main__":
    main()
