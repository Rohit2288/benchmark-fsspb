"""Validation pipeline."""

from __future__ import annotations
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from algorithm.fuzzy import TriangularFuzzyNumber
from generator.reference_solvers import greedy_center


@dataclass
class ValidationResult:
    passed: bool
    failed_checks: List[str] = field(default_factory=list)
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    def __bool__(self): return self.passed


def _load_schema():
    p = Path(__file__).resolve().parent.parent / "schema" / "instance.schema.json"
    if not p.exists(): return None
    with open(p) as f: return json.load(f)


def validate_instance(instance: Dict[str, Any]) -> ValidationResult:
    failed = []
    diag = {}
    schema = _load_schema()
    if schema is not None:
        try:
            import jsonschema
            jsonschema.validate(instance, schema)
        except ImportError:
            diag["schema_check"] = "skipped"
        except jsonschema.ValidationError as e:
            failed.append("CHECK-1 (schema): " + str(e.message))
            return ValidationResult(False, failed, diag)
    items = instance["items"]
    T_L = instance["target"]["T_L"]
    T_M = instance["target"]["T_M"]
    T_R = instance["target"]["T_R"]
    witness = instance["witness"]
    metadata = instance["metadata"]
    for i, a in enumerate(items):
        if a <= 0:
            failed.append(f"CHECK-2: items[{i}]={a} <= 0")
            return ValidationResult(False, failed, diag)
    total = sum(items)
    if not (0 < T_L <= T_M <= T_R <= total):
        failed.append(f"CHECK-3: bad target ({T_L},{T_M},{T_R}) total={total}")
        return ValidationResult(False, failed, diag)
    declared = float(metadata["spread_ratio"])
    actual = (T_R - T_L) / T_M
    if abs(actual - declared) > 0.05 * declared and abs(actual - declared) > 1e-3:
        failed.append(f"CHECK-4: spread {actual:.4f} vs declared {declared:.4f}")
        return ValidationResult(False, failed, diag)
    S_0 = sum(items[i] for i in witness["subset_indices"])
    if S_0 != witness["subset_sum"]:
        failed.append(f"CHECK-5a: witness sum {S_0} vs declared {witness['subset_sum']}")
        return ValidationResult(False, failed, diag)
    if not (T_L <= S_0 <= T_R):
        failed.append(f"CHECK-5b: witness {S_0} not in [{T_L},{T_R}]")
        return ValidationResult(False, failed, diag)
    tfn = TriangularFuzzyNumber(T_L=T_L, T_M=T_M, T_R=T_R)
    mu_w = tfn.mu(S_0)
    if mu_w < 0.5:
        failed.append(f"CHECK-5c: mu(witness)={mu_w:.4f} < 0.5")
        return ValidationResult(False, failed, diag)
    diag["witness_mu"] = mu_w
    gc = greedy_center(items, tfn)
    if gc["mu"] >= 1.0:
        failed.append("CHECK-6: greedy_center solves to mu=1 (trivial)")
        return ValidationResult(False, failed, diag)
    diag["greedy_center_mu"] = gc["mu"]
    k = len(witness["subset_indices"])
    n = len(items)
    if not (2 <= k <= n - 2):
        failed.append(f"CHECK-7: witness size {k} not in [2,{n-2}]")
        return ValidationResult(False, failed, diag)
    int64_max = 2 ** 63 - 1
    if total > int64_max or T_R > int64_max:
        failed.append("CHECK-8: exceeds int64")
        return ValidationResult(False, failed, diag)
    return ValidationResult(True, [], diag)