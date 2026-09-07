"""
run_null_baseline_all.py — runs null_baseline_mismatched_stimulus.py once per
registered model type, since that script always tests exactly ONE
architecture per invocation by design (it never sweeps model_registry.
MODEL_SPECS the way run_paradigmN_*.py does). This is the "no need to
remember/type 5 separate commands" wrapper for that.

Covers the 5 model types that make up the standard sweep: conv/linear,
conv/nonlinear, transformer/attn, conv_simple/nonlinear,
transformer_simple/attn -- the same 5 (architecture, variant) pairs as
model_registry.MODEL_SPECS, just run one at a time against the null-baseline
script instead of concurrently against the paradigm scripts.

Usage:
    python run_null_baseline_all.py                  # all 5 model types, full run
    python run_null_baseline_all.py --smoke-test      # fast wiring check, all 5
    python run_null_baseline_all.py --fold 2          # just fold 2, all 5
    python run_null_baseline_all.py --n-null-draws 50 --max-workers 1

Any extra CLI args are forwarded verbatim to every
null_baseline_mismatched_stimulus.py invocation (e.g. --smoke-test, --fold,
--n-null-draws, --max-workers, --epochs, --patience, --batch-size,
--feature-sets, --no-plots). Do not pass --model-family/--variants here --
this script sets those itself, once per model type.
"""

import subprocess
import sys
from pathlib import Path

# (--model-family, --variants) pairs mirroring model_registry.MODEL_SPECS'
# 5 (architecture, variant) pairs. `None` variants omit --variants entirely
# and let null_baseline_mismatched_stimulus.py's own
# MODEL_REGISTRY[family]['default_null_variant'] resolve it.
NULL_BASELINE_SPECS = [
    ('conv', 'linear'),
    ('conv', 'nonlinear'),
    ('transformer', None),
    ('conv_simple', None),
    ('transformer_simple', None),
]

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / 'null_baseline_mismatched_stimulus.py'


def _run(model_family, variants, forwarded_args):
    label = f'{model_family}/{variants}' if variants else model_family
    args = [sys.executable, str(SCRIPT), '--model-family', model_family]
    if variants is not None:
        args += ['--variants', variants]
    args += forwarded_args

    print(f"\n{'=' * 70}\nRunning: {' '.join(args[1:])}\n{'=' * 70}")
    proc = subprocess.run(args, cwd=HERE)
    return label, proc.returncode == 0


def main():
    forwarded_args = sys.argv[1:]
    for flag in ('--model-family', '--variants'):
        if flag in forwarded_args:
            raise SystemExit(
                f"run_null_baseline_all.py sets {flag} itself (once per model type) -- "
                f"don't pass it on the command line.")

    results = [_run(family, variants, forwarded_args) for family, variants in NULL_BASELINE_SPECS]

    print(f"\n{'=' * 70}\nNULL BASELINE SWEEP SUMMARY\n{'=' * 70}")
    all_passed = True
    for label, passed in results:
        status = 'PASS' if passed else 'FAIL'
        print(f"  [{status}] {label}")
        all_passed = all_passed and passed

    if all_passed:
        print("\nALL NULL BASELINE RUNS PASSED")
        sys.exit(0)
    else:
        print("\nSOME NULL BASELINE RUNS FAILED -- see output above")
        sys.exit(1)


if __name__ == '__main__':
    main()
