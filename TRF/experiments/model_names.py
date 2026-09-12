"""model_names.py — formal display names for model identifiers and
generalization_holdout paradigm identifiers, for plots/tables ONLY
(paper_figures.ipynb and the plotting helpers in analyze_results.py /
generalization_holdout/analyze_holdout_results.py).

The lower_case_with_underscores identifiers below (model_tag/model_variant/
'model' column values, and paradigm identifiers, used throughout this
codebase for filtering, groupby, and pickle-filename/directory lookups) are
NOT renamed anywhere else -- only matplotlib titles/legends/tick labels and
notebook-displayed DataFrames go through MODEL_DISPLAY_NAMES /
format_model_name / format_model_table / PARADIGM_DISPLAY_NAMES /
format_paradigm_name.
"""

import pandas as pd

MODEL_DISPLAY_NAMES = {
    'boosting': 'Boosting',
    'sklearn_ridge': 'Ridge (scikit-learn)',
    'mne_ridge': 'Ridge Regression',
    'conv_linear': 'Conv (Linear)',
    'conv_nonlinear': 'Conv (Non-Linear)',
    'conv_separable': 'Conv (Separable)',
    'conv_simple': 'Conv (Unrestricted)',
    'transformer_attn': 'Transformer',
    'transformer_simple': 'Trans (Unrestricted)',
}


FEATURE_SET_LABELS = {
    'acoustic': 'Acoustic (envelope + onsets)',
    'acoustic_and_surprisal': 'Full (+ surprisal + entropy)',
}


# Formal display names for the generalization_holdout paradigm identifiers
# (generalization_holdout.analyze_holdout_results.PARADIGM_ORDER), for plots/
# tables in paper_figures.ipynb only -- edit the values below to whatever
# more descriptive titles the paper should use; the keys must keep matching
# PARADIGM_ORDER's identifiers.
PARADIGM_DISPLAY_NAMES = {
    'null_baseline': 'Null Baseline',
    'paradigm1_memorization_ceiling': 'Memorization Ceiling',
    'paradigm2_within_subject_across_stimulus': 'Hold-out Songs',
    'paradigm3_across_subject_within_stimulus': 'Hold-out Subjects',
    'paradigm4_across_subject_across_stimulus': 'Hold-out Song & Subject',
}


# Linear vs. non-linear model family, for the Figure 3 dumbbell split in
# analyze_results.plot_model_comparison (paper's non-linearity comparison).
# Deliberately omits 'conv_separable' -- unclear which family a separable
# convolution belongs to and it isn't in that figure's model list -- so an
# unlisted model_tag raises KeyError via is_linear_model rather than being
# silently mis-categorized.
MODEL_CATEGORY = {
    'boosting': 'linear',
    'sklearn_ridge': 'linear',
    'mne_ridge': 'linear',
    'conv_linear': 'linear',
    'conv_nonlinear': 'nonlinear',
    'conv_simple': 'nonlinear',
    'transformer_attn': 'nonlinear',
    'transformer_simple': 'nonlinear',
}


def is_linear_model(model_tag):
    """True/False for a known model_tag; raises KeyError for one not in
    MODEL_CATEGORY rather than guessing its family."""
    return MODEL_CATEGORY[model_tag] == 'linear'


def format_feature_set_name(name):
    """Formal display name for a feature_set value, matching the wording
    already used in plot_model_comparison's legend (analyze_results.py).
    Falls back to `name` unchanged if it isn't in FEATURE_SET_LABELS."""
    return FEATURE_SET_LABELS.get(name, name)


def format_paradigm_name(name):
    """Formal display name for a generalization_holdout paradigm identifier
    (e.g. 'paradigm4_across_subject_across_stimulus'). Falls back to `name`
    unchanged if it isn't in PARADIGM_DISPLAY_NAMES."""
    return PARADIGM_DISPLAY_NAMES.get(name, name)


def format_model_name(name):
    """Formal display name for `name`. Falls back to `name` unchanged if
    it isn't in MODEL_DISPLAY_NAMES (e.g. a new model variant not yet
    added here), so an unrecognized identifier degrades gracefully
    instead of raising or disappearing."""
    return MODEL_DISPLAY_NAMES.get(name, name)


_DEFAULT_MODEL_COLUMNS = ('Model', 'model', 'model_variant', 'model_tag', 'variant_a', 'variant_b')


def format_model_table(df, columns=_DEFAULT_MODEL_COLUMNS):
    """Copy of `df` with formal display names substituted for raw model
    identifiers, for `display()` only. Any name in `columns` that exists
    as a regular column or as an index/MultiIndex level is mapped through
    MODEL_DISPLAY_NAMES; everything else is left untouched. Never mutates
    `df` in place -- the original stays keyed by the raw
    model_tag/model_variant strings the rest of the analysis pipeline
    joins/filters/saves-to-csv on.
    """
    df = df.copy()
    for col in columns:
        if col in df.columns:
            df[col] = df[col].map(format_model_name)

    if isinstance(df.index, pd.MultiIndex):
        for level in df.index.names:
            if level in columns:
                pos = df.index.names.index(level)
                df.index = df.index.set_levels(df.index.levels[pos].map(format_model_name), level=level)
    elif df.index.name in columns:
        df.index = df.index.map(format_model_name)

    return df
