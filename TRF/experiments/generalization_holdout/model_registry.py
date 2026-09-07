"""
model_registry.py — maps a model_family string ('conv' | 'transformer') to
the pieces training_harness.train_pooled / run_common.run_fold need to build,
train, and score that family's model, so the shared "train + evaluate + save"
loop in run_common.py stays model-family-agnostic. Every entry only wires
together functions/constants that already live in that family's own
TRF_*.py script (TRF_conv.py / TRF_transformer.py) -- no model or training
logic is duplicated here, matching each script "owning its full training
loop" (see EVALUATION_NOTES.md).

Registry entry shape
---------------------
    model_ctor_factory(variant, **arch_kwargs) -> (n_features, n_channels) -> nn.Module
        A constructor factory: called once per (feature_set, variant) in
        run_fold, closing over that variant's architecture hyperparameters,
        so the returned callable only needs the two things that vary per
        fold (n_features, n_channels) -- exactly the shape
        training_harness.train_pooled's `model_ctor` param expects.
    extract_kernel(model, variant) -> weights ndarray or None
        Mirrors TRF_conv.extract_kernel's contract. None for architectures
        with no single linear kernel (transformer, conv_simple,
        transformer_simple -- see each family's own TRF_*.py module
        docstring).
    valid_variants : set[str]
        Guards against e.g. `--model-family transformer --variants linear`
        silently building the (only) 'attn' model under a 'linear' label.
    default_variants : str
        Comma-separated, used to resolve `--variants` when not passed.
    default_null_variant : str
        Single variant used by null_baseline_mismatched_stimulus.py's
        default when `--variants` isn't passed.
    arch_kwargs : dict
        Architecture hyperparameters, baked into model_ctor_factory's
        closure (NOT forwarded into train_pooled) but also merged into the
        saved pickle's extra_meta['hyperparams'] for documentation.
    train_loop_kwargs : dict
        Family-agnostic optimizer/loop hyperparameters (epochs, lr,
        weight_decay, patience, batch_size, seed) -- forwarded into
        train_pooled.
    window_samples, hop_samples : int
        Sourced per-family so a future divergence between families'
        windowing constants wouldn't silently use the wrong one (today
        they're numerically identical across every registered family:
        448/384).

MODEL_SPECS
-----------
The default sweep run_common.run_all_folds runs when neither the caller nor
--model-family picks a single architecture: one (architecture, variant) pair
per registered entry below, all dispatched concurrently (see
run_common.py's --max-workers) and sharing one SubjectCache, so this is the
single source of truth for "what counts as the full comparison." Add a new
model_family to MODEL_REGISTRY *and* a line here (or uncomment the
placeholder below) to fold a new architecture into that sweep -- nothing
else needs to change, run_common.py reads this list directly.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # experiments/, not a package

import TRF_conv
import TRF_transformer
import TRF_conv_simple
import TRF_transformer_simple
import TRF_sklearn
import TRF_mne
import TRF_boosting
import linear_trainers


def _conv_model_ctor_factory(variant, **arch_kwargs):
    def ctor(n_features, n_channels):
        return TRF_conv.StimToEEG(n_features, n_channels, variant, **arch_kwargs)
    return ctor


def _transformer_model_ctor_factory(variant, **arch_kwargs):
    def ctor(n_features, n_channels):
        return TRF_transformer.StimToEEGTransformer(n_features, n_channels, **arch_kwargs)
    return ctor


def _conv_simple_model_ctor_factory(variant, **arch_kwargs):
    def ctor(n_features, n_channels):
        return TRF_conv_simple.SimpleStimToEEG(n_features, n_channels, **arch_kwargs)
    return ctor


def _transformer_simple_model_ctor_factory(variant, **arch_kwargs):
    def ctor(n_features, n_channels):
        return TRF_transformer_simple.StimToEEGTransformer(n_features, n_channels, **arch_kwargs)
    return ctor


MODEL_REGISTRY = {
    'conv': dict(
        model_ctor_factory=_conv_model_ctor_factory,
        extract_kernel=TRF_conv.extract_kernel,
        valid_variants={'linear', 'separable', 'nonlinear'},
        default_variants='linear,nonlinear',
        default_null_variant='nonlinear',
        arch_kwargs=dict(hidden=TRF_conv.HIDDEN, n_blocks=TRF_conv.N_BLOCKS),
        train_loop_kwargs=dict(
            epochs=TRF_conv.EPOCHS, lr=TRF_conv.LR, weight_decay=TRF_conv.WEIGHT_DECAY,
            patience=TRF_conv.EARLY_STOP_PATIENCE, batch_size=TRF_conv.BATCH_SIZE,
            seed=TRF_conv.SEED,
        ),
        window_samples=TRF_conv.WINDOW_SAMPLES, hop_samples=TRF_conv.HOP_SAMPLES,
    ),
    'transformer': dict(
        model_ctor_factory=_transformer_model_ctor_factory,
        extract_kernel=lambda model, variant: None,
        valid_variants={'attn'},
        default_variants='attn',
        default_null_variant='attn',
        # attn_lag_min/attn_lag_max are REQUIRED positional args on
        # StimToEEGTransformer (no default) -- must be included here or
        # model construction TypeErrors immediately.
        arch_kwargs=dict(
            attn_lag_min=TRF_transformer.ATTN_LAG_MIN, attn_lag_max=TRF_transformer.ATTN_LAG_MAX,
            dim=TRF_transformer.DIM, depth=TRF_transformer.DEPTH, heads=TRF_transformer.HEADS,
            mlp_dim=TRF_transformer.MLP_DIM, dropout=TRF_transformer.DROPOUT,
            audio_encoder_stride=TRF_transformer.AUDIO_ENCODER_STRIDE,
        ),
        train_loop_kwargs=dict(
            epochs=TRF_transformer.EPOCHS, lr=TRF_transformer.LR,
            weight_decay=TRF_transformer.WEIGHT_DECAY, patience=TRF_transformer.EARLY_STOP_PATIENCE,
            batch_size=TRF_transformer.BATCH_SIZE, seed=TRF_transformer.SEED,
        ),
        window_samples=TRF_transformer.WINDOW_SAMPLES, hop_samples=TRF_transformer.HOP_SAMPLES,
    ),
    'conv_simple': dict(
        model_ctor_factory=_conv_simple_model_ctor_factory,
        extract_kernel=lambda model, variant: None,   # no single linear kernel -- see TRF_conv_simple.py
        valid_variants={'nonlinear'},
        default_variants='nonlinear',
        default_null_variant='nonlinear',
        arch_kwargs=dict(hidden=TRF_conv_simple.HIDDEN),
        train_loop_kwargs=dict(
            epochs=TRF_conv_simple.EPOCHS, lr=TRF_conv_simple.LR,
            weight_decay=TRF_conv_simple.WEIGHT_DECAY, patience=TRF_conv_simple.EARLY_STOP_PATIENCE,
            batch_size=TRF_conv_simple.BATCH_SIZE, seed=TRF_conv_simple.SEED,
        ),
        window_samples=TRF_conv_simple.WINDOW_SAMPLES, hop_samples=TRF_conv_simple.HOP_SAMPLES,
    ),
    'transformer_simple': dict(
        model_ctor_factory=_transformer_simple_model_ctor_factory,
        extract_kernel=lambda model, variant: None,   # no single linear kernel -- see TRF_transformer_simple.py
        valid_variants={'attn'},
        default_variants='attn',
        default_null_variant='attn',
        # NOTE: no attn_lag_min/attn_lag_max here, unlike 'transformer' --
        # TRF_transformer_simple.StimToEEGTransformer has no lag-window
        # constructor args at all (that's the whole point of the script).
        arch_kwargs=dict(
            dim=TRF_transformer_simple.DIM, depth=TRF_transformer_simple.DEPTH,
            heads=TRF_transformer_simple.HEADS, mlp_dim=TRF_transformer_simple.MLP_DIM,
            dropout=TRF_transformer_simple.DROPOUT,
            audio_encoder_stride=TRF_transformer_simple.AUDIO_ENCODER_STRIDE,
        ),
        train_loop_kwargs=dict(
            epochs=TRF_transformer_simple.EPOCHS, lr=TRF_transformer_simple.LR,
            weight_decay=TRF_transformer_simple.WEIGHT_DECAY,
            patience=TRF_transformer_simple.EARLY_STOP_PATIENCE,
            batch_size=TRF_transformer_simple.BATCH_SIZE, seed=TRF_transformer_simple.SEED,
        ),
        window_samples=TRF_transformer_simple.WINDOW_SAMPLES,
        hop_samples=TRF_transformer_simple.HOP_SAMPLES,
    ),
    # ── Closed-form / coordinate-descent linear families ──────────────────
    # No model_ctor_factory / train_loop_kwargs in the gradient sense: these
    # are fit in one shot by their own `trainer` (linear_trainers.py) instead
    # of training_harness.train_pooled -- see run_common.run_fold's
    # `entry.get('trainer')` branch. window_samples/hop_samples=None: full
    # trial mode, matching how TRF_sklearn.py/TRF_mne.py/TRF_boosting.py
    # already operate (no windowing needed for a closed-form/boosting fit).
    'sklearn_ridge': dict(
        model_ctor_factory=None,
        extract_kernel=lambda model, variant: model.weights,
        valid_variants={'ridge'},
        default_variants='ridge',
        default_null_variant='ridge',
        arch_kwargs=dict(ridge_alphas=[float(a) for a in TRF_sklearn.RIDGE_ALPHAS]),
        train_loop_kwargs=dict(),
        window_samples=None, hop_samples=None,
        trainer=linear_trainers.train_sklearn_ridge,
    ),
    'mne_ridge': dict(
        model_ctor_factory=None,
        extract_kernel=lambda model, variant: model.weights,
        valid_variants={'ridge'},
        default_variants='ridge',
        default_null_variant='ridge',
        arch_kwargs=dict(ridge_alphas=[float(a) for a in TRF_mne.RIDGE_ALPHAS]),
        train_loop_kwargs=dict(),
        window_samples=None, hop_samples=None,
        trainer=linear_trainers.train_mne_ridge,
    ),
    'boosting': dict(
        model_ctor_factory=None,
        extract_kernel=lambda model, variant: model.weights,
        valid_variants={'l1'},
        default_variants='l1',
        default_null_variant='l1',
        arch_kwargs=dict(basis=TRF_boosting.BASIS, partitions=TRF_boosting.PARTITIONS,
                          error=TRF_boosting.ERROR),
        train_loop_kwargs=dict(),
        window_samples=None, hop_samples=None,
        trainer=linear_trainers.train_boosting,
    ),
}


# The full default sweep run_common.run_all_folds runs when no single
# architecture is selected (via --model-family or a caller override). One
# (architecture, variant) pair per line; every family currently registered
# above has exactly one variant worth including here by default (conv's
# 'separable' is deliberately left out of the default sweep -- it's an
# ablation of 'nonlinear', not one of the three architectures being compared
# -- run it explicitly with --model-family conv --variants separable).
MODEL_SPECS = [
    ('conv', 'linear'),
    ('conv', 'nonlinear'),
    ('transformer', 'attn'),
    ('conv_simple', 'nonlinear'),
    ('transformer_simple', 'attn'),
]


if __name__ == '__main__':
    # Smoke test: confirm both registry entries can actually construct their
    # model from arch_kwargs alone, on random (n_features, n_channels), and
    # that MODEL_SPECS only references architectures/variants that actually
    # exist in MODEL_REGISTRY (catches a stale/typo'd MODEL_SPECS entry
    # before it ever reaches run_common.py).
    for family, entry in MODEL_REGISTRY.items():
        if entry['model_ctor_factory'] is None:
            # Closed-form/coordinate-descent family (sklearn_ridge, mne_ridge,
            # boosting): no nn.Module to construct from random (n_features,
            # n_channels) alone -- entry['trainer'] fits directly from real
            # fold data instead (see linear_trainers.py). Just confirm the
            # trainer hook itself is wired.
            assert callable(entry.get('trainer')), \
                f"{family}: model_ctor_factory is None but no callable 'trainer' entry"
            print(f"[model_registry] {family}: no model_ctor_factory (uses "
                  f"trainer={entry['trainer'].__name__}) OK")
            continue
        for variant in entry['valid_variants']:
            ctor = entry['model_ctor_factory'](variant, **entry['arch_kwargs'])
            model = ctor(n_features=2, n_channels=64)
            assert model is not None
            print(f"[model_registry] {family}/{variant}: constructed "
                  f"{type(model).__name__} OK")

    for arch, variant in MODEL_SPECS:
        assert arch in MODEL_REGISTRY, f"MODEL_SPECS: unknown architecture {arch!r}"
        assert variant in MODEL_REGISTRY[arch]['valid_variants'], \
            f"MODEL_SPECS: {variant!r} is not a valid variant for {arch!r}"
    print(f"[model_registry] MODEL_SPECS: all {len(MODEL_SPECS)} spec(s) reference "
          f"valid (architecture, variant) pairs OK")

    print("SMOKE TEST PASSED")
