"""
smoke_test_all.py — runs every run_paradigmN_*.py script and the null
baseline with --smoke-test, once per model_family in model_registry.py
(conv and transformer, plus whatever else gets registered later), and once
more per run_paradigmN_*.py script with NO --model-family flag at all -- the
new default multi-architecture sweep (model_registry.MODEL_SPECS,
run concurrently) -- then prints a single PASS/FAIL summary. This is the one
command to run for an end-to-end sanity check (manifest -> fold split ->
dataset build -> registry -> training -> eval -> pickle save, all wired
together, for every registered architecture AND the default sweep that runs
them together) before attempting any full-scale (many-hour) real training
run.

Usage:
    python smoke_test_all.py
"""

import subprocess
import sys
from pathlib import Path

from model_registry import MODEL_REGISTRY

PARADIGM_SCRIPTS = [
    'run_paradigm1_memorization_ceiling.py',
    'run_paradigm2_within_subject_across_stimulus.py',
    'run_paradigm3_across_subject_within_stimulus.py',
    'run_paradigm4_across_subject_across_stimulus.py',
]
SCRIPTS = PARADIGM_SCRIPTS + ['null_baseline_mismatched_stimulus.py']

HERE = Path(__file__).resolve().parent


def _run(key, args):
    print(f"\n{'=' * 70}\nRunning: python {key}\n{'=' * 70}")
    proc = subprocess.run(
        [sys.executable, *args], cwd=HERE, capture_output=True, text=True,
    )
    print(proc.stdout[-4000:])
    if proc.returncode != 0:
        print(proc.stderr[-4000:])
    return proc.returncode == 0


def main():
    results = {}

    # One run per registered architecture, per script -- exercises every
    # model_registry entry in isolation (unaffected by whether it's part of
    # the default sweep in MODEL_SPECS).
    for model_family in MODEL_REGISTRY:
        for script in SCRIPTS:
            key = f'{script} --model-family {model_family} --smoke-test'
            results[key] = _run(key, [str(HERE / script), '--model-family', model_family, '--smoke-test'])

    # One run per paradigm script with NO --model-family -- the new default:
    # every spec in model_registry.MODEL_SPECS, run concurrently, sharing
    # one SubjectCache. Not run for null_baseline_mismatched_stimulus.py,
    # which always tests exactly one architecture by design (see its own
    # --model-family default-resolution logic) and isn't part of the sweep.
    for script in PARADIGM_SCRIPTS:
        key = f'{script} (default sweep, no --model-family) --smoke-test'
        results[key] = _run(key, [str(HERE / script), '--smoke-test'])

    print(f"\n{'=' * 70}\nSMOKE TEST SUMMARY\n{'=' * 70}")
    all_passed = True
    for key, passed in results.items():
        status = 'PASS' if passed else 'FAIL'
        print(f"  [{status}] {key}")
        all_passed = all_passed and passed

    if all_passed:
        print("\nALL SMOKE TESTS PASSED")
        sys.exit(0)
    else:
        print("\nSOME SMOKE TESTS FAILED -- see output above")
        sys.exit(1)


if __name__ == '__main__':
    main()
