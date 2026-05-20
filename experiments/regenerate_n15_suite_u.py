"""regenerate_n15_suite_u.py — Recover corrupted n=15 Suite U instances.

Background:
  96 of the Suite U instance files (all n=15) were accidentally overwritten
  with stdout output during a buggy ablation script run. The experiment
  results in results/experiment_v2_U.csv are unaffected (they were produced
  before the corruption), but the source files themselves now need to be
  regenerated for the benchmark to be reproducible.

  Each filename encodes the seed: fsspb2-U-<dist>-n<N>-d<dd>-<asym>-s<NN>.json
  So we can deterministically regenerate the exact same instances by feeding
  the v2 generator the same parameters. Then we verify the regenerated
  true_optimum_mu matches the value recorded in the CSV.

  Also produces a SHA-256 manifest of all 866 v2 instances to prevent silent
  corruption in the future.

Usage (from project root):
    python regenerate_n15_suite_u.py [--dry-run]
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

# Repo imports — point to the v2 generator
sys.path.insert(0, str(Path(__file__).resolve().parent))
from generator.generate_v2 import build_suite_U_instance


REPO_ROOT = Path(__file__).resolve().parent
SUITE_U_DIR = REPO_ROOT / "instances_out_v2" / "instances" / "suite_U"
CSV_PATH = REPO_ROOT / "results" / "experiment_v2_U.csv"
MANIFEST_PATH = REPO_ROOT / "instances_out_v2" / "MANIFEST.sha256"

# fsspb2-U-bimodal-n15-d01-l2-s00 -> dist, n, d_code, asym_code, seed
ID_RE = re.compile(
    r"^fsspb2-U-(?P<dist>[a-z_]+)-n(?P<n>\d+)-d(?P<d_code>\d+)-"
    r"(?P<asym_code>l2|r2|sym)-s(?P<seed>\d+)$"
)

# These codes are the v2 generator's convention. Adjust if your generator
# uses different mappings.
SPREAD_RATIO_FROM_CODE = {
    "01": 0.01,
    "05": 0.05,
}
ASYM_FROM_CODE = {
    "l2": 2.0,   # left-skewed: delta_L = 2 * delta_R
    "r2": 0.5,   # right-skewed: delta_L = 0.5 * delta_R
    "sym": 1.0,  # symmetric
}


def parse_filename(stem: str) -> dict | None:
    m = ID_RE.match(stem)
    if not m:
        return None
    return {
        "distribution": m.group("dist"),
        "n": int(m.group("n")),
        "spread_ratio": SPREAD_RATIO_FROM_CODE.get(m.group("d_code")),
        "asymmetry": ASYM_FROM_CODE.get(m.group("asym_code")),
        "seed": int(m.group("seed")),
    }


def is_file_corrupted(path: Path) -> bool:
    if path.stat().st_size < 200:
        return True
    try:
        with open(path) as f:
            json.load(f)
        return False
    except json.JSONDecodeError:
        return True


def find_corrupted_files() -> list[Path]:
    corrupted = []
    for p in sorted(SUITE_U_DIR.rglob("*.json")):
        if is_file_corrupted(p):
            corrupted.append(p)
    return corrupted


def load_csv_truth() -> dict[str, dict]:
    """Map instance_id -> {'true_optimum_mu': float, 'fhga_best_mu': float}."""
    truth = {}
    if not CSV_PATH.exists():
        print(f"WARN: {CSV_PATH} not found, can't verify regenerated files.")
        return truth
    with open(CSV_PATH) as f:
        for r in csv.DictReader(f):
            try:
                truth[r["instance_id"]] = {
                    "true_optimum_mu": float(r["true_optimum_mu"]),
                    "fhga_best_mu": float(r["fhga_best_mu"]),
                }
            except (KeyError, ValueError):
                pass
    return truth


def regenerate_one(path: Path, params: dict) -> tuple[bool, str]:
    """Regenerate one file. Returns (success, message)."""
    try:
        inst, attempts = build_suite_U_instance(
            n=params["n"],
            dist=params["distribution"],
            delta=params["spread_ratio"],
            asym=params["asymmetry"],
            seed=params["seed"],
        )
    except TypeError as e:
        return False, f"generator signature mismatch: {e}"
    except Exception as e:
        return False, f"generation failed: {type(e).__name__}: {e}"

    # Write the regenerated instance back to disk (match the project's
    # canonical 2-space indent style; the generator outputs with no indent,
    # but the on-disk files we just inspected used indent=2).
    with open(path, "w") as f:
        json.dump(inst, f, indent=2)
    return True, f"ok (attempts={attempts})"


def verify_against_csv(path: Path, truth: dict[str, dict]) -> tuple[bool, str]:
    """Read regenerated file, check its true_optimum_mu matches the CSV row."""
    with open(path) as f:
        inst = json.load(f)
    iid = inst["instance_id"]
    if iid not in truth:
        return False, f"instance_id {iid} not in CSV"
    csv_true = truth[iid]["true_optimum_mu"]
    new_true = (inst.get("metadata", {})
                    .get("construction", {})
                    .get("v2_axes", {})
                    .get("true_optimum_mu"))
    if new_true is None:
        new_true = inst.get("witness", {}).get("mu_value")
    if new_true is None:
        return False, "regenerated file has no true_optimum_mu"
    if abs(csv_true - new_true) > 1e-9:
        return False, (f"MISMATCH: CSV true_opt={csv_true:.10f} "
                       f"regen true_opt={new_true:.10f}")
    return True, "verified"


def compute_manifest() -> dict[str, str]:
    """Walk all v2 instance files and compute SHA-256 of each."""
    manifest = {}
    root = REPO_ROOT / "instances_out_v2" / "instances"
    for p in sorted(root.rglob("*.json")):
        with open(p, "rb") as f:
            h = hashlib.sha256(f.read()).hexdigest()
        rel = p.relative_to(REPO_ROOT)
        manifest[str(rel)] = h
    return manifest


def write_manifest(manifest: dict[str, str], path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for rel, h in sorted(manifest.items()):
            f.write(f"{h}  {rel}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true",
                    help="Identify corrupted files but do not regenerate")
    ap.add_argument("--skip-verify", action="store_true",
                    help="Regenerate but do not verify against CSV")
    ap.add_argument("--skip-manifest", action="store_true",
                    help="Skip writing the SHA-256 manifest at the end")
    args = ap.parse_args()

    print(f"Scanning {SUITE_U_DIR}")
    corrupted = find_corrupted_files()
    print(f"Found {len(corrupted)} corrupted files.")
    if not corrupted:
        print("Nothing to do.")
    else:
        print(f"First 3 corrupted paths:")
        for p in corrupted[:3]:
            print(f"  {p.relative_to(REPO_ROOT)}")

    if args.dry_run:
        print("--dry-run set, exiting before regeneration")
        return

    # Phase 1: regenerate
    truth = load_csv_truth() if not args.skip_verify else {}
    successes = 0
    failures = []
    mismatches = []
    for p in corrupted:
        params = parse_filename(p.stem)
        if params is None:
            failures.append((p, "filename did not parse"))
            continue
        if params["spread_ratio"] is None or params["asymmetry"] is None:
            failures.append((p, f"unknown d_code or asym_code: {p.stem}"))
            continue
        ok, msg = regenerate_one(p, params)
        if not ok:
            failures.append((p, msg))
            continue
        if not args.skip_verify and truth:
            vok, vmsg = verify_against_csv(p, truth)
            if not vok:
                mismatches.append((p, vmsg))
                continue
        successes += 1

    print(f"\nRegeneration complete:")
    print(f"  Successes (regenerated + verified): {successes}")
    print(f"  Failures during regeneration:       {len(failures)}")
    print(f"  Mismatches against CSV:             {len(mismatches)}")

    if failures:
        print("\nFirst 5 regeneration failures:")
        for p, msg in failures[:5]:
            print(f"  {p.name}: {msg}")
    if mismatches:
        print("\nFirst 5 verification mismatches:")
        for p, msg in mismatches[:5]:
            print(f"  {p.name}: {msg}")
        print("\nIMPORTANT: If mismatches are non-empty, the regenerated files")
        print("do NOT match the recorded results. Likely causes:")
        print("  1. The v2 generator's RNG seeding changed since the original run.")
        print("  2. The asymmetry/spread_ratio code mapping in this script is wrong.")
        print("  3. The original generation used different parameters than what's")
        print("     encoded in the filename.")
        print("If mismatches persist, the cleanest path is to re-run the v2")
        print("experiments on the regenerated files and update the CSV.")

    # Phase 2: write manifest of ALL files (including the regenerated ones)
    if not args.skip_manifest:
        print(f"\nComputing SHA-256 manifest of all v2 instances...")
        manifest = compute_manifest()
        write_manifest(manifest, MANIFEST_PATH)
        print(f"  Wrote {MANIFEST_PATH}")
        print(f"  {len(manifest)} files hashed")


if __name__ == "__main__":
    main()