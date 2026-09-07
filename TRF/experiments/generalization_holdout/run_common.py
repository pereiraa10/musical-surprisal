"""
run_common.py — shared "train + evaluate + save" loop for one Fold, plus the
--smoke-test / --fold CLI plumbing, reused by every run_paradigmN_*.py entry
script and null_baseline_mismatched_stimulus.py. The only thing that differs
between paradigms is *how* a Fold is built (splits.py); once a Fold exists,
running it is identical, so that loop lives here once instead of copy-pasted
four times.

Model-family selection used to be a single required choice (--model-family,
default 'conv') resolved through model_registry.MODEL_REGISTRY. It's now
optional: by default, run_all_folds runs every (architecture, variant) pair
in model_registry.MODEL_SPECS -- the full registered sweep (e.g. conv/linear,
conv/nonlinear, transformer/attn, and eventually conv_simple/nonlinear,
transformer_simple/attn once those are added) -- dispatched across
--max-workers concurrent threads that all share the caller's SubjectCache, so
each subject's (expensive) PreparedSubject preprocessing still happens once
per script run, not once per architecture. Pass --model-family to restrict to
one architecture (optionally with --variants to restrict further within it) --
that's the only case --variants is meaningful, since it selects WITHIN one
architecture and doesn't apply across a multi-architecture sweep.

This file itself has no architecture-specific code: model construction,
hyperparameters, and windowing constants are all sourced per-family from the
registry.

Thread-safety: SubjectCache (dataset_pool.py) is locked internally so
concurrent specs can't double-build or race on the same subject/dataset.
matplotlib's pyplot state and the per-fold manifest file are NOT safe to
touch from multiple threads at once, so both are serialized here through
_IO_LOCK -- only the plotting/manifest-writing tail of each spec's work
blocks on that lock; the actual (expensive) training runs fully concurrently.
"""

import argparse
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # experiments/, not a package

import results as res

from dataset_pool import MultiSubjectWindowDataset
from model_registry import MODEL_REGISTRY, MODEL_SPECS
from training_harness import train_pooled, evaluate_full_trials
from results_io import BASE_RESULTS_DIR, fold_dir, save_holdout_result
from splits import Fold, log_fold_manifest
from TRF_conv import DEVICE

# Guards matplotlib (pyplot's current-figure state isn't thread-safe) and the
# per-fold manifest file (harmless but pointless to write concurrently from
# every spec's thread for the same fold). Training itself -- the expensive
# part -- is NOT behind this lock and runs fully concurrently across specs.
_IO_LOCK = threading.Lock()


def build_arg_parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument('--smoke-test', action='store_true',
                    help='Restrict to 1 fold, <=2 trials/subject per split, 3 epochs, '
                         'patience=2, batch_size=8, one feature_set, and write to '
                         'results/_smoke_test/ instead of the real output dir. Runs '
                         'every resolved spec (not just one) so this also exercises the '
                         'concurrent multi-spec dispatch path.')
    p.add_argument('--fold', type=int, default=None,
                    help='Restrict to a single fold index (default: run every fold).')
    p.add_argument('--feature-sets', default=None,
                    help='Comma-separated feature_set subset (default: every feature_set in config).')
    p.add_argument('--model-family', default=None, choices=list(MODEL_REGISTRY),
                    help="Restrict the run to one architecture from "
                         "model_registry.MODEL_REGISTRY. Default: run the full sweep in "
                         "model_registry.MODEL_SPECS -- every registered (architecture, "
                         "variant) pair (e.g. conv/linear, conv/nonlinear, transformer/attn) "
                         "-- across --max-workers concurrent workers, so you don't have to "
                         "pick one architecture per invocation.")
    p.add_argument('--variants', default=None,
                    help="Comma-separated variants WITHIN --model-family (default: that "
                         "family's own default_variants). Only valid together with "
                         "--model-family -- it selects variants of ONE architecture, and "
                         "doesn't apply across the full multi-architecture sweep.")
    p.add_argument('--max-workers', type=int, default=None,
                    help='How many (architecture, variant) specs to train concurrently, as '
                         'threads sharing one SubjectCache. Default: one worker per spec '
                         'being run (full parallelism). Concurrent workers share one compute '
                         'device (CPU or GPU/MPS); pass --max-workers 1 to fall back to fully '
                         'sequential execution if you hit contention, hangs, or no real '
                         'speedup on this machine.')
    p.add_argument('--epochs', type=int, default=None)
    p.add_argument('--patience', type=int, default=None)
    p.add_argument('--batch-size', type=int, default=None)
    p.add_argument('--no-plots', action='store_true', help='Skip alignment/topo PNG generation.')
    return p


def shrink_fold_for_smoke_test(fold, max_per_subject=2, max_test_subjects=2,
                                max_val_subjects=2, max_train_subjects=4):
    """Cap BOTH the number of distinct subjects touched (per role) AND the
    trials/subject within each split, so SubjectCache only builds
    PreparedSubject for a handful of subjects total -- fast wiring check,
    not a real training run.

    Capping subjects per role (not just trials/subject) matters for
    paradigms 1/2, where train_subjects == val_subjects == test_subjects
    (every subject participates in every role) -- without this, a
    trials-per-subject-only cap would still touch all 20 subjects' full
    preprocessing pipeline. For paradigms 3/4 (disjoint role subject sets)
    this also naturally preserves at least a few train/val/test subjects
    each, so training still has non-empty train_keys/val_keys.
    """
    keep_test = list(dict.fromkeys(fold.test_subjects))[:max_test_subjects]
    keep_val = list(dict.fromkeys(fold.val_subjects))[:max_val_subjects]
    keep_train = list(dict.fromkeys(fold.train_subjects))[:max_train_subjects]
    keep_subjects = set(keep_test) | set(keep_val) | set(keep_train)

    def _cap(keys):
        seen = {}
        out = []
        for s, i in keys:
            if s not in keep_subjects:
                continue
            n = seen.get(s, 0)
            if n < max_per_subject:
                out.append((s, i))
                seen[s] = n + 1
        return out

    train_keys, val_keys, test_keys = _cap(fold.train_keys), _cap(fold.val_keys), _cap(fold.test_keys)

    tr, va, te = set(train_keys), set(val_keys), set(test_keys)
    assert tr.isdisjoint(va) and tr.isdisjoint(te) and va.isdisjoint(te), \
        "shrink_fold_for_smoke_test: introduced leakage while shrinking"
    assert train_keys and val_keys, \
        "shrink_fold_for_smoke_test: shrunk fold has an empty train or val split"

    def _present(subjects, keys):
        present = {s for s, _ in keys}
        return [s for s in subjects if s in present]

    return Fold(
        fold.paradigm, fold.fold_idx, train_keys, val_keys, test_keys,
        train_subjects=_present(fold.train_subjects, train_keys),
        val_subjects=_present(fold.val_subjects, val_keys),
        test_subjects=_present(fold.test_subjects, test_keys),
        train_songs=fold.train_songs, val_songs=fold.val_songs, test_songs=fold.test_songs,
    )


def run_fold(fold, config, cache, feature_sets, variants, base_results_dir,
             window_samples=None, hop_samples=None,
             window_dataset_cls=MultiSubjectWindowDataset, make_window_dataset_cls=None,
             model_family='conv', architecture=None, extra_meta_base=None, plot=True,
             debug=False, compute_null_stats=None, **train_kwargs):
    """Train + evaluate + save pickles for one Fold, across every
    (feature_set, variant) combination. Returns list of saved paths.

    model_family : output-naming tag, forwarded verbatim into
        res.build_result/res.result_filename (e.g. 'conv', 'transformer', or
        'conv_null' for the null baseline's distinctly-tagged pickles).
    architecture : which model_registry.MODEL_REGISTRY entry actually builds
        the model. Defaults to `model_family` (the common case: the two are
        the same string) -- only needs to differ when model_family is purely
        a naming tag, e.g. null_baseline_mismatched_stimulus.py passes
        model_family='conv_null', architecture='conv'.
    window_samples, hop_samples : default to the resolved architecture's own
        registry values (see model_registry.py) when not given explicitly.

    make_window_dataset_cls : optional callable(ds_by_subject, feature_keys,
        fold) -> a MultiSubjectWindowDataset-shaped class, called once per
        feature_set (before the variant loop) to override `window_dataset_cls`.
        Used by null_baseline_mismatched_stimulus.py to build a
        feature_set-specific mismatched-pairing table and hand back a bound
        MismatchedMultiSubjectWindowDataset without duplicating this loop.

    compute_null_stats : optional callable(model, ds_by_subject, feature_keys,
        test_subject, subj_test_keys, Y_true, Y_pred, trial_boundaries,
        channel_names, fold, feature_set, variant) -> dict, called once per
        (feature_set, variant, test_subject) right after evaluate_full_trials,
        with the result merged into that result's extra_meta (and therefore
        into the saved pickle's meta dict). Used by
        null_baseline_mismatched_stimulus.py to attach a permutation-style
        null r distribution to each result without retraining the model.

    Called once per (tag, architecture, variant) "spec" by run_all_folds,
    possibly from multiple threads concurrently for the same fold -- see
    _IO_LOCK above. `cache` (SubjectCache) is internally locked and safe to
    share across those threads; everything else here is either per-call
    local state or an append to this call's own `saved_paths` list.
    """
    entry = MODEL_REGISTRY[architecture or model_family]
    window_samples = window_samples if window_samples is not None else entry['window_samples']
    hop_samples = hop_samples if hop_samples is not None else entry['hop_samples']

    out_dir = fold_dir(fold, base_results_dir)
    with _IO_LOCK:
        log_fold_manifest(fold, out_path=out_dir / f'{fold.paradigm}_fold{fold.fold_idx}_manifest.txt')

    all_keys = sorted(set(fold.train_keys) | set(fold.val_keys) | set(fold.test_keys))
    effective_train_kwargs = {**entry['train_loop_kwargs'], **entry['arch_kwargs'], **train_kwargs}
    train_loop_kwargs = {**entry['train_loop_kwargs'], **train_kwargs}
    saved_paths = []
    for feature_set in feature_sets:
        feature_keys = config.feature_sets[feature_set]
        ds_by_subject = cache.datasets_for_keys(all_keys, feature_set, window_samples, hop_samples)
        n_channels = next(iter(ds_by_subject.values())).n_channels

        this_window_dataset_cls = (
            make_window_dataset_cls(ds_by_subject, feature_keys, fold)
            if make_window_dataset_cls is not None else window_dataset_cls)

        for variant in variants:
            if variant not in entry['valid_variants']:
                raise ValueError(
                    f"variant {variant!r} is not valid for architecture "
                    f"{architecture or model_family!r} (valid: {sorted(entry['valid_variants'])})")
            trainer_fn = entry.get('trainer')
            if trainer_fn is not None:
                # Closed-form/coordinate-descent families (sklearn_ridge,
                # mne_ridge, boosting -- see linear_trainers.py): no
                # model_ctor/DataLoader; the trainer fits directly from
                # ds_by_subject's full-trial arrays and returns a prediction
                # adapter satisfying the same model(x)/model.eval() contract
                # evaluate_full_trials/compute_null_stats already expect, so
                # nothing below this branch needs to know the difference.
                # pairing_table recovers null_baseline_mismatched_stimulus.py's
                # already-built mismatched pairing (bound into
                # this_window_dataset_cls as a functools.partial keyword) so a
                # linear family's null baseline genuinely trains on wrong
                # pairing too, without that script needing any changes.
                pairing_table = getattr(this_window_dataset_cls, 'keywords', {}).get('pairing_table')
                model, tr_mse, v_mse, v_r = trainer_fn(
                    entry, variant, ds_by_subject, fold.train_keys, fold.val_keys,
                    feature_keys, n_channels, config, debug, pairing_table=pairing_table)
            else:
                model_ctor = entry['model_ctor_factory'](variant, **entry['arch_kwargs'])
                model, tr_mse, v_mse, v_r = train_pooled(
                    ds_by_subject, fold.train_keys, fold.val_keys,
                    n_features=len(feature_keys), n_channels=n_channels, model_ctor=model_ctor,
                    window_dataset_cls=this_window_dataset_cls, debug=debug, **train_loop_kwargs)
            weights = entry['extract_kernel'](model, variant)
            training_history = {'train_mse': tr_mse, 'val_mse': v_mse, 'val_r': v_r}
            # Ridge families stash best_alpha/alpha_selection on the adapter
            # (see linear_trainers.py); absent (None) for every other family.
            best_alpha = getattr(model, 'best_alpha', None)
            alpha_selection = getattr(model, 'alpha_selection', None)

            for test_subject in fold.test_subjects:
                subj_test_keys = sorted(k for k in fold.test_keys if k[0] == test_subject)
                if not subj_test_keys:
                    continue
                Y_pred, Y_true, trial_boundaries = evaluate_full_trials(
                    model, subj_test_keys, ds_by_subject, feature_keys)

                extra_meta = {
                    'paradigm': fold.paradigm, 'fold': fold.fold_idx,
                    'train_subjects': fold.train_subjects, 'val_subjects': fold.val_subjects,
                    'test_subjects': fold.test_subjects,
                    'train_songs': fold.train_songs, 'val_songs': fold.val_songs,
                    'test_songs': fold.test_songs,
                    'hyperparams': {**effective_train_kwargs, 'variant': variant,
                                    'window_samples': window_samples, 'hop_samples': hop_samples},
                }
                if extra_meta_base:
                    extra_meta.update(extra_meta_base)

                if compute_null_stats is not None:
                    null_meta = compute_null_stats(
                        model=model, ds_by_subject=ds_by_subject, feature_keys=feature_keys,
                        test_subject=test_subject, subj_test_keys=subj_test_keys,
                        Y_true=Y_true, Y_pred=Y_pred, trial_boundaries=trial_boundaries,
                        channel_names=ds_by_subject[test_subject].channel_names,
                        fold=fold, feature_set=feature_set, variant=variant)
                    extra_meta.update(null_meta)

                result = res.build_result(
                    subject=test_subject, subject_type=config.subject_type[test_subject],
                    feature_set=feature_set, feature_keys=feature_keys, model_family=model_family,
                    model_variant=variant, channel_names=ds_by_subject[test_subject].channel_names,
                    Y_true=Y_true, Y_pred=Y_pred, trial_boundaries=trial_boundaries,
                    weights=weights, training_history=training_history, extra_meta=extra_meta,
                    best_alpha=best_alpha, alpha_selection=alpha_selection,
                )
                path = res.result_filename(out_dir, test_subject, model_family, feature_set, variant=variant)
                with _IO_LOCK:
                    save_holdout_result(path, result, plot=plot)
                saved_paths.append(path)
                print(f"  [{fold.paradigm} fold{fold.fold_idx}] {test_subject} | {feature_set} | "
                      f"{model_family}_{variant}: mean r = {result['r_per_channel'].mean():.4f}")
    return saved_paths


def _resolve_specs(args, model_family, architecture):
    """Resolve the list of (tag, architecture, variant) triples one
    run_all_folds call should run.

    Precedence: an explicit `model_family`/`architecture` passed by the
    CALLER (e.g. null_baseline_mismatched_stimulus.py's
    model_family='conv_null', architecture='conv') wins; otherwise
    `--model-family`/`--variants` from the CLI restrict to one architecture;
    otherwise (nothing specified anywhere) run the full sweep in
    model_registry.MODEL_SPECS, one spec per registered (architecture,
    variant) pair.
    """
    resolved_family = model_family if model_family is not None else args.model_family
    resolved_arch = architecture if architecture is not None else resolved_family

    if resolved_family is not None or resolved_arch is not None:
        tag = resolved_family or resolved_arch
        arch = resolved_arch or resolved_family
        variants = (args.variants.split(',') if args.variants is not None
                    else MODEL_REGISTRY[arch]['default_variants'].split(','))
        return [(tag, arch, v) for v in variants]

    if args.variants is not None:
        raise ValueError(
            "--variants requires --model-family: it selects variants WITHIN one "
            "architecture and doesn't apply across the full multi-architecture sweep. "
            "Pass --model-family to use --variants, or drop --variants to run every "
            "spec in model_registry.MODEL_SPECS.")
    return [(arch, arch, variant) for arch, variant in MODEL_SPECS]


def _run_one_spec(fold, config, cache, feature_sets, tag, arch, variant, base_results_dir,
                   window_dataset_cls, make_window_dataset_cls, compute_null_stats,
                   extra_meta_base, args, train_kwargs):
    return run_fold(
        fold, config, cache, feature_sets, [variant], base_results_dir,
        window_dataset_cls=window_dataset_cls, make_window_dataset_cls=make_window_dataset_cls,
        model_family=tag, architecture=arch, extra_meta_base=extra_meta_base,
        plot=not args.no_plots, debug=args.smoke_test, compute_null_stats=compute_null_stats,
        **train_kwargs)


def run_all_folds(paradigm_name, folds, config, cache, args, model_family=None,
                   architecture=None, extra_meta_base=None,
                   window_dataset_cls=MultiSubjectWindowDataset,
                   make_window_dataset_cls=None, compute_null_stats=None):
    """Shared driver for a run_paradigmN_*.py __main__ block: applies
    --smoke-test/--fold/--feature-sets/--model-family/--variants/
    --max-workers/--epochs/--patience/--batch-size, then runs every resolved
    (tag, architecture, variant) spec for each selected fold -- concurrently,
    across --max-workers threads, all sharing `cache`.

    model_family, architecture : forwarded to _resolve_specs; pass both
        explicitly only when the caller needs a single, distinctly-tagged
        architecture regardless of CLI flags (the null baseline's
        model_family='conv_null', architecture='conv' pattern). Leave both
        None (the default) to let --model-family/--variants (or, absent
        those, the full MODEL_SPECS sweep) decide -- this is what every
        run_paradigmN_*.py script should do now: just
        `run_all_folds(PARADIGM_NAME, folds, config, cache, args)`, no need
        to look up or forward a model_registry key yourself.
    """
    if args.fold is not None:
        folds = [f for f in folds if f.fold_idx == args.fold]
        if not folds:
            raise ValueError(f"--fold {args.fold} not found for {paradigm_name}")

    feature_sets = (args.feature_sets.split(',') if args.feature_sets
                     else list(config.feature_sets))
    specs = _resolve_specs(args, model_family, architecture)

    train_kwargs = {}
    if args.epochs is not None:
        train_kwargs['epochs'] = args.epochs
    if args.patience is not None:
        train_kwargs['patience'] = args.patience
    if args.batch_size is not None:
        train_kwargs['batch_size'] = args.batch_size

    base_results_dir = BASE_RESULTS_DIR
    if args.smoke_test:
        folds = [shrink_fold_for_smoke_test(folds[0])]
        feature_sets = feature_sets[:1]
        # Deliberately NOT truncating `specs` here (unlike feature_sets/folds
        # above): smoke tests are the one place that actually exercises the
        # concurrent multi-spec dispatch path below (ThreadPoolExecutor,
        # _IO_LOCK, torch.set_num_threads redistribution) end to end. Each
        # spec is still cheap here -- 3 epochs on <=2 trials/subject.
        train_kwargs = {'epochs': 3, 'patience': 2, 'batch_size': 8}
        base_results_dir = BASE_RESULTS_DIR / '_smoke_test'
        print(f"[{paradigm_name}] --smoke-test: 1 fold, <=2 trials/subject/split, "
              f"feature_sets={feature_sets}, specs={specs}, {train_kwargs}")

    max_workers = args.max_workers if args.max_workers is not None else len(specs)
    max_workers = max(1, min(max_workers, len(specs)))
    if max_workers > 1:
        # PyTorch's own intra-op parallelism (torch.get_num_threads()) would
        # otherwise have every one of these `max_workers` training loops try
        # to claim ALL of the machine's CPU threads for its own ops --
        # max_workers-way oversubscription. Give each spec a fair share
        # instead. Only meaningful on CPU; CUDA/MPS ops don't consult this.
        if DEVICE.type == 'cpu':
            per_worker_threads = max(1, (os.cpu_count() or max_workers) // max_workers)
            torch.set_num_threads(per_worker_threads)
            print(f"[{paradigm_name}] max_workers={max_workers} on CPU -- "
                  f"torch.set_num_threads({per_worker_threads}) to avoid oversubscription.")
        else:
            print(f"[{paradigm_name}] max_workers={max_workers} on {DEVICE.type} -- concurrent "
                  f"threads share one {DEVICE.type} device; if you see errors, hangs, or no "
                  f"real speedup, rerun with --max-workers 1.")

    all_saved = []
    for fold in folds:
        print(f"\n[{paradigm_name}] fold {fold.fold_idx}: running {len(specs)} spec(s) "
              f"({', '.join(f'{tag}/{variant}' for tag, _, variant in specs)}) "
              f"with max_workers={max_workers}")
        if max_workers == 1:
            for tag, arch, variant in specs:
                all_saved += _run_one_spec(
                    fold, config, cache, feature_sets, tag, arch, variant, base_results_dir,
                    window_dataset_cls, make_window_dataset_cls, compute_null_stats,
                    extra_meta_base, args, train_kwargs)
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futures = [
                    pool.submit(
                        _run_one_spec, fold, config, cache, feature_sets, tag, arch, variant,
                        base_results_dir, window_dataset_cls, make_window_dataset_cls,
                        compute_null_stats, extra_meta_base, args, train_kwargs)
                    for tag, arch, variant in specs
                ]
                for future in futures:
                    all_saved += future.result()   # re-raises any worker's exception here

    if args.smoke_test:
        _smoke_test_checks(paradigm_name, folds, all_saved)
    return all_saved


def _smoke_test_checks(paradigm_name, folds, saved_paths):
    """Post-hoc assertions proving the smoke-test run actually wired
    together correctly: pickle round-trip + expected fields present."""
    import pickle
    assert saved_paths, f"[{paradigm_name}] smoke test produced no output pickles"
    for path in saved_paths:
        assert path.exists(), f"[{paradigm_name}] {path} was not written"
        with open(path, 'rb') as f:
            result = pickle.load(f)
        meta = result['meta']
        assert meta['subject'], f"{path}: missing meta['subject']"
        assert result['r_per_channel'].shape == (len(meta['channel_names']),), \
            f"{path}: r_per_channel shape mismatch"
        assert meta.get('paradigm') and meta.get('fold') is not None, \
            f"{path}: missing paradigm/fold in meta (extra_meta wiring broken)"
        assert not any(_isnan(x) for x in result['training_history']['val_r']), \
            f"{path}: NaN in val_r history"
    print(f"[{paradigm_name}] SMOKE TEST PASSED ({len(saved_paths)} pickles round-tripped OK)")


def _isnan(x):
    return x != x
