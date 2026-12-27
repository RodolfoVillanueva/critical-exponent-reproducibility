"""Recalculate the S25.2 row screen and S22 maxima from the four saved runs."""
import argparse
import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
KEY = "escenario verdad grilla variante Tc ventana".split()
LIMITS = {"RMSE": 1e-13, "sesgo": 1e-13, "chi2_red_pred": 1e-22}


def key(row):
    return tuple(row[k] for k in KEY)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def changed(a, b):
    x, y = float(a), float(b)
    if math.isinf(x) or math.isinf(y):
        raise ValueError("infinite fit parameter")
    return math.isnan(x) != math.isnan(y) or abs(x-y) > 1e-6


def read(root):
    fits = rows(root / "datos/v3/admisibilidad.csv")
    by_key = {key(row): row for row in fits}
    check(len(fits) == len(by_key) == 2254, "unexpected or duplicate fit keys")
    s0 = [r for r in rows(root / "datos/v5/prediccion_bidireccional.csv") if r["datos"] == "S0"]
    check(len(s0) == 16, "incomplete S0")
    maxima = {}
    for col, bound in LIMITS.items():
        vals = [abs(float(r[col])) for r in s0]
        check(all(v < bound for v in vals), f"S22: {root.name} {col}")
        maxima[col] = max(vals)
    return by_key, maxima


def screen(ref, actual):
    check(ref.keys() == actual.keys(), "different fit keys")
    def paired(rows):
        return {k[:-1] for k in rows if k[-1] == "20-40" and
                rows[k]["admisible"] == rows[k[:-1]+("30-40",)]["admisible"] == "True"}
    check(paired(ref) == paired(actual), "paired support changed")
    return {k for k, row in actual.items() if any(changed(row[c], ref[k][c]) for c in ("beta", "gamma"))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actual", type=Path, help="Additional full output directory to screen")
    args = parser.parse_args()
    ref, maxima = read(HERE.parent / "reference")
    registry = json.loads((HERE.parent / "tools/known_platform_discrepancies.json").read_text(encoding="utf8"))
    known = {key(e["row_key"]) for e in registry["entries"] if e["file"] == "datos/v3/admisibilidad.csv"}
    check(len(known) == 7, "unexpected registry")
    result = {"reference": maxima}
    union = set()
    for name in ("linux", "macos", "windows"):
        actual, maxima = read(HERE / name)
        flagged = screen(ref, actual)
        union.update(flagged)
        result[name] = {"maxima": maxima, "flagged_keys": sorted(flagged)}
    check(union == known, f"screen/registry mismatch: {union ^ known}")
    hashes = json.loads((HERE / "isolation.json").read_text(encoding="utf8"))
    for os in ("ubuntu", "windows"):
        values = [hashes[f"iso-{os}-latest-py3.14.{patch}-thr{threads}"] for patch in (10, 11) for threads in ("1", "default")]
        result[os + "_distinct_isolation_hashes"] = len(set(values))
    if args.actual:
        actual, maxima = read(args.actual)
        flagged = screen(ref, actual)
        check(flagged <= known, f"unregistered: {flagged-known}")
        result["additional"] = {"maxima": maxima, "flagged_keys": sorted(flagged)}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
