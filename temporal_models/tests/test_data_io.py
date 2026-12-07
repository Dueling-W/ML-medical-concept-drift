"""Tests that dataset validation rejects corrupted stream samples."""
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data_io  # noqa: E402


def corrupted_copy(ds):
    return {
          key: (deepcopy(item) if key == "meta" else
              {name: value.copy() for name, value in item.items()}
              if isinstance(item, dict) and key != "target" else item)
        for key, item in ds.items()
    }


def run_tests():
    ds = data_io.load_dataset()
    tests = []

    def expect_failure(name, mutate):
        bad = corrupted_copy(ds)
        mutate(bad)
        try:
            data_io.check_dataset(bad)
        except AssertionError as exc:
            tests.append((name, True, str(exc)))
        else:
            tests.append((name, False, "validation accepted the corrupted dataset"))

    def shift_label(bad):
        bad["stream"]["label_available"][5] -= 1

    def remove_origin(bad):
        for key in bad["stream"]:
            bad["stream"][key] = bad["stream"][key][np.arange(len(bad["stream"][key])) != 10]
        bad["meta"]["n_samples"]["stream"] -= 1

    def change_raw_count(bad):
        bad["stream"]["y_raw"][0] += 1

    def add_nan(bad):
        bad["pretrain"]["X"][3, 2, 0] = float("nan")

    def change_weekday(bad):
        bad["stream"]["X"][20, -1, 1:] = bad["stream"]["X"][20, -1, 1:][::-1]

    def delay_pretrain_label(bad):
        bad["pretrain"]["label_day"][-1] = bad["stream"]["origin"][0]

    def shift_target(bad):
        bad["pretrain"]["target_day"][0] += 1

    for name, mutate in [
        ("label available too early", shift_label),
        ("missing stream origin", remove_origin),
        ("raw target count changed", change_raw_count),
        ("NaN in model inputs", add_nan),
        ("weekday channel changed", change_weekday),
        ("pre-train label known too late", delay_pretrain_label),
        ("target day shifted", shift_target),
    ]:
        expect_failure(name, mutate)

    failures = 0
    for name, passed, message in tests:
        print(f"{'PASS' if passed else 'FAIL'}  {name}" + (f": {message}" if not passed else ""))
        failures += not passed
    print(f"\n{len(tests) - failures} passed, {failures} failed")
    return failures


if __name__ == "__main__":
    raise SystemExit(run_tests())