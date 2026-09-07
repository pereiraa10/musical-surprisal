"""
analyze_holdout_results.py — cross-fold/cross-paradigm result aggregation
for generalization_holdout, mirroring analyze_results.combine_model_results'
shape/columns but adapted for this folder's nested per-paradigm/per-fold
layout (results/<paradigm>/fold<k>/*.pkl instead of a single flat
results/<pickle_folder>/ directory).

Why not reuse analyze_results.combine_model_results directly: it hardcodes
a cwd-relative `Path("results") / pickle_folder` glob (non-recursive) and
its regex only captures (subject, model_tag, feature_set) -- no fold/
paradigm columns, and this folder's pickles live several directories deep.
compare_models.discover_results IS reused as-is (see run scripts /
__main__ below) for single-directory (i.e. single fold) comparisons, since
it already accepts an absolute Path and doesn't assume `Sub\\d+` naming.

permutation_test is reused as-is from compare_models (identical
implementation to analyze_results.permutation_test).
"""

import itertools
import pickle
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats as sstats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # experiments/, not a package
# generalization_holdout/ itself: needed for `from results_io import ...`
# below when this module is imported as `generalization_holdout.
# analyze_holdout_results` (e.g. from a notebook one level up) rather than
# run directly -- run directly, Python auto-adds a script's own directory to
# sys.path[0], which is what every run_paradigmN_*.py / null_baseline_*.py
# script in this package silently relies on for its own sibling imports
# (dataset_pool, splits, model_registry, ...); imported as a submodule, that
# auto-add doesn't happen, so it's inserted explicitly here instead.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from compare_models import permutation_test  # noqa: F401 (re-exported for callers)

from results_io import BASE_RESULTS_DIR
from model_names import format_model_name, format_feature_set_name

_FILENAME_RE = re.compile(r'^(.+?)__(.+?)__(.+?)\.pkl$')


def combine_holdout_results(results_dir=BASE_RESULTS_DIR, models=None):
    """Load every `*__*__*.pkl` under `results_dir` (recursively, so it
    covers every paradigm/fold subdirectory) into a long-format DataFrame:
    one row per (subject, channel), with paradigm/fold/model/feature_set/r
    columns -- the per-channel explode mirrors
    analyze_results.combine_model_results' `channel` row granularity.

    `models`, if given, restricts to those model_tag values (e.g.
    ['conv_linear', 'conv_nonlinear', 'conv_null_nonlinear']).
    """
    rows = []
    for path in sorted(Path(results_dir).rglob('*.pkl')):
        m = _FILENAME_RE.match(path.name)
        if not m:
            continue
        subject_from_name, model_tag, feature_set_from_name = m.groups()

        with open(path, 'rb') as f:
            result = pickle.load(f)
        meta = result['meta']
        model_tag = model_tag if not meta.get('model_variant') else \
            f"{meta['model_family']}_{meta['model_variant']}"
        if models is not None and model_tag not in models:
            continue

        r_per_channel = np.asarray(result['r_per_channel'])
        channel_names = meta.get('channel_names') or list(range(len(r_per_channel)))
        # null_baseline_mismatched_stimulus.py's per-draw permutation null
        # (see make_compute_null_stats): mean/SD of the empirical null r
        # distribution per channel, plus the real r's z-score/percentile
        # against it. None for every non-null-baseline result.
        null_mean = meta.get('null_r_distribution_mean')
        null_std = meta.get('null_r_distribution_std')
        null_z = meta.get('null_z_score')
        null_pct = meta.get('null_percentile')
        for ch_idx, (ch_name, r) in enumerate(zip(channel_names, r_per_channel)):
            rows.append({
                'subject': meta['subject'],
                'subject_type': meta.get('subject_type'),
                'paradigm': meta.get('paradigm'),
                'fold': meta.get('fold'),
                'model_tag': model_tag,
                'feature_set': meta['feature_set'],
                'channel': ch_name,
                'channel_idx': ch_idx,
                'r': r,
                'null_baseline': meta.get('null_baseline', False),
                'null_r_mean': null_mean[ch_idx] if null_mean is not None else None,
                'null_r_std': null_std[ch_idx] if null_std is not None else None,
                'null_z_score': null_z[ch_idx] if null_z is not None else None,
                'null_percentile': null_pct[ch_idx] if null_pct is not None else None,
                'file_path': str(path),
            })
        del result

    if not rows:
        raise ValueError(f"No result pickles found under {results_dir}")
    return pd.DataFrame(rows)


def verify_combine_holdout_results(combined_df, n_check=10, atol=1e-6, seed=42):
    """Spot-check combine_holdout_results against the raw pickles it read
    from, mirroring analyze_results.verify_combine_model_results."""
    rng = np.random.default_rng(seed)
    paths = combined_df['file_path'].unique()
    sample_paths = rng.choice(paths, size=min(n_check, len(paths)), replace=False)
    for path in sample_paths:
        with open(path, 'rb') as f:
            result = pickle.load(f)
        df_rows = combined_df[combined_df['file_path'] == path].sort_values('channel_idx')
        expected_r = np.asarray(result['r_per_channel'])
        got_r = df_rows['r'].to_numpy()
        assert np.allclose(got_r, expected_r, atol=atol), f"mismatch for {path}"
    print(f"verify_combine_holdout_results: {len(sample_paths)} pickles checked, all match")


# ── Paradigm/model canonicalization + subject-level aggregation ──────────────
#
# Moved here from generalization_holdout_review.ipynb's "Summary of Results"
# section (unchanged in behavior) so paper_figures.ipynb and any other
# notebook can import this analysis layer instead of re-deriving it. See that
# notebook's own inline comments (preserved below) for the reasoning behind
# each design choice -- summarized: model_registry.py has FOUR architecture
# families (conv, transformer, conv_simple, transformer_simple), so a
# prefix-strip of '^(conv|transformer)_' mishandles 'conv_simple_nonlinear'
# and 'transformer_simple_attn'; conv_simple and transformer_simple each have
# exactly one registered variant, so their family name doubles as the label.

# 'boosting_l1', 'mne_ridge_null_ridge', 'mne_ridge_ridge', 'sklearn_ridge_null_ridge', 'sklearn_ridge_ridge'

PARADIGM_ORDER = [
    'null_baseline',
    'paradigm4_across_subject_across_stimulus',
    'paradigm3_across_subject_within_stimulus',
    'paradigm2_within_subject_across_stimulus',
    'paradigm1_memorization_ceiling',
]
PARADIGM_LABELS = {
    'null_baseline': 'null',
    'paradigm4_across_subject_across_stimulus': 'paradigm4',
    'paradigm3_across_subject_within_stimulus': 'paradigm3',
    'paradigm2_within_subject_across_stimulus': 'paradigm2',
    'paradigm1_memorization_ceiling': 'paradigm1',
}
FEATURE_SETS = ['acoustic', 'acoustic_and_surprisal']

MODEL_SPECS_FOR_ANALYSIS = [
    ('conv', 'linear', 'conv_linear'),
    ('conv', 'nonlinear', 'conv_nonlinear'),
    ('conv', 'separable', 'conv_separable'),
    ('boosting', 'l1', 'boosting'),
    ('mne_ridge', 'ridge', 'mne_ridge'),
    ('transformer', 'attn', 'transformer_attn'),
    ('conv_simple', 'nonlinear', 'conv_simple'),
    ('transformer_simple', 'attn', 'transformer_simple'),
]

MODEL_TAG_TO_VARIANT = {}
for _family, _variant, _label in MODEL_SPECS_FOR_ANALYSIS:
    MODEL_TAG_TO_VARIANT[f'{_family}_{_variant}'] = _label
    MODEL_TAG_TO_VARIANT[f'{_family}_null_{_variant}'] = _label

# 'conv_separable' deliberately excluded (ablation of 'nonlinear', not one of
# the five architectures the paper compares) -- still in MODEL_TAG_TO_VARIANT
# so it maps cleanly instead of showing up as an unmapped-tag warning.
MODEL_VARIANTS = ['boosting', 'mne_ridge', 'conv_linear', 'conv_nonlinear', 'transformer_attn', 'conv_simple', 'transformer_simple']

# Fixed, qualitative per-model-variant color, keyed by name (not position) so
# a given model is always the same color across figures/panels regardless of
# subsetting or ordering of `model_variants` at call time. Used by
# plot_ordered_generalization_line_plot -- deliberately NOT the
# acoustic/acoustic_and_surprisal color dicts in plot_generalization_boxplots
# / plot_null_and_memorization_gaps, which encode feature_set, not model
# identity. Covers every label in MODEL_SPECS_FOR_ANALYSIS, including
# 'sklearn_ridge'/'conv_separable' which aren't in the default MODEL_VARIANTS.
MODEL_VARIANT_COLORS = {
    'boosting': '#2a78d6',
    'mne_ridge': '#eb6834',
    'sklearn_ridge': '#c9a227',
    'conv_linear': '#1baf7a',
    'conv_nonlinear': '#eda100',
    'conv_separable': '#7f7f7f',
    'transformer_attn': '#4a3aa7',
    'conv_simple': '#e87ba4',
    'transformer_simple': '#e34948',
}


def build_subj_r(combined_holdout_df, model_variants=MODEL_VARIANTS):
    """Collapse `combine_holdout_results`'s channel-level long df to one row
    per (paradigm, model_variant, feature_set, subject) -- the unit of
    replication for every stat/plot below (paper §3.5: channels within a
    subject are correlated, so channel-level n would overstate power).

    Folds are pooled per subject first (`subj_fold_r`) so paradigm 2 (same
    subject retested in every song-rotation fold) collapses to one number per
    subject instead of one per (subject, fold); paradigms with subject-disjoint
    folds (null/3/4) pass straight through since each subject only ever
    appears in one fold. Returns subj_r with an ordered categorical
    `paradigm` column (PARADIGM_ORDER) and rows restricted to `model_variants`.
    """
    df = combined_holdout_df.copy()
    df['model_variant'] = df['model_tag'].map(MODEL_TAG_TO_VARIANT)
    unmapped = df.loc[df['model_variant'].isna(), 'model_tag'].unique()
    if len(unmapped):
        print(f"[warn] {len(unmapped)} model_tag(s) not in MODEL_TAG_TO_VARIANT, dropped from "
              f"model_variant analysis: {sorted(unmapped)}")

    subj_fold_r = (
        df.groupby(['paradigm', 'fold', 'model_tag', 'model_variant', 'feature_set', 'subject', 'subject_type'],
                    observed=True)['r']
        .mean()
        .reset_index()
    )
    subj_r = (
        subj_fold_r
        .groupby(['paradigm', 'model_tag', 'model_variant', 'feature_set', 'subject', 'subject_type'], observed=True)['r']
        .mean()
        .reset_index()
        .dropna(subset=['model_variant'])
    )
    subj_r = subj_r[subj_r['model_variant'].isin(model_variants)]
    subj_r['paradigm'] = pd.Categorical(subj_r['paradigm'], categories=PARADIGM_ORDER, ordered=True)
    return subj_r


def subj_series(subj_r, paradigm, variant, feature_set):
    """subj_r rows for one (paradigm, model_variant, feature_set), as a
    pandas Series of r indexed by subject -- the building block every paired
    comparison below uses to align two conditions by subject."""
    sub = subj_r[(subj_r['paradigm'] == paradigm) & (subj_r['model_variant'] == variant)
                 & (subj_r['feature_set'] == feature_set)]
    return sub.set_index('subject')['r']


def paradigm4_vs_null_matched(subj_r, variant, feature_set):
    """Paradigm 4 (full n=20) mean r subsetted down to the null-baseline's
    subject set, plus the permutation p-value for that matched comparison
    against the null baseline -- factored out of `build_main_results_table`
    (which uses this exact computation for its 'Paradigm 4 (matched, n=...)'
    / 'p (Paradigm 4 vs. null, matched n)' columns) so any other caller
    reuses the identical subject intersection + `permutation_test` call
    (default seed=42) instead of a second, potentially-drifting
    implementation of the same subsampling. `plot_ordered_generalization_line_plot`'s
    significance markers are built from this.

    Returns (matched_r, matched_n, p_val), or (nan, 0, nan) if there's no
    subject overlap between null_baseline and paradigm4 for this
    (variant, feature_set) -- same no-overlap behavior as
    `build_main_results_table`.
    """
    null_s = subj_series(subj_r, 'null_baseline', variant, feature_set)
    p4_s = subj_series(subj_r, 'paradigm4_across_subject_across_stimulus', variant, feature_set)
    common = sorted(set(null_s.index) & set(p4_s.index))
    if not common:
        return np.nan, 0, np.nan
    p4_matched = p4_s.loc[common]
    _, p_val = permutation_test(null_s.loc[common].values, p4_matched.values)
    return p4_matched.mean(), len(common), p_val


def paradigm4_vs_null_pvalues(subj_r, model_variants=MODEL_VARIANTS, feature_sets=FEATURE_SETS):
    """`paradigm4_vs_null_matched`'s p-value over every (model_variant,
    feature_set) combo, as the `p4_significance` table
    `plot_ordered_generalization_line_plot` expects. A combo with no
    null-baseline/paradigm4 subject overlap is omitted (rather than a NaN
    row), matching `paradigm4_vs_null_matched`'s own no-overlap behavior.

    Returns a DataFrame with columns ['model_variant', 'feature_set',
    'p_value'].
    """
    rows = []
    for variant in model_variants:
        for fs in feature_sets:
            _, matched_n, p_val = paradigm4_vs_null_matched(subj_r, variant, fs)
            if matched_n == 0:
                continue
            rows.append({'model_variant': variant, 'feature_set': fs, 'p_value': p_val})
    return pd.DataFrame(rows)


def bootstrap_ci_diff(x, y, n_boot=10000, ci=0.95, seed=0):
    """95% bootstrap CI for mean(x) - mean(y), resampling subject positions
    jointly (x and y must already be aligned to the same subject order)."""
    rng = np.random.default_rng(seed)
    n = len(x)
    idx = rng.integers(0, n, size=(n_boot, n))
    diffs = x[idx].mean(axis=1) - y[idx].mean(axis=1)
    lo, hi = np.percentile(diffs, [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100])
    return lo, hi


def cohens_d_paired(x, y):
    """Paired Cohen's d_z = mean(x - y) / std(x - y, ddof=1)."""
    diff = x - y
    sd = diff.std(ddof=1)
    return diff.mean() / sd if sd > 0 else np.nan


def variance_components(df_subset):
    """Fit r ~ 1 with subject, channel, and (if >1 fold present) fold as
    crossed variance components on a channel-level df_subset (one row per
    subject x channel x fold, e.g. one (paradigm, model_variant, feature_set)
    slice of combined_holdout_df). subject and channel are crossed, not
    nested (every subject shares the same 64-channel montage), and
    statsmodels' MixedLM doesn't support genuinely crossed random effects
    directly -- the standard workaround is a single dummy top-level `groups`
    column with each crossed factor folded into `vc_formula` instead
    (documented statsmodels pattern for crossed random effects, e.g. the
    Pastes/Batch-Cask example in their docs).

    Returns a dict of variances (raw + percent of total) plus a `converged`
    flag -- when a variance component's true value is near zero, REML
    optimization can land on a boundary solution, so `converged` should be
    checked before trusting a row's percentages at face value.
    """
    import statsmodels.formula.api as smf

    data = df_subset.copy()
    data['_grp'] = 'all'
    vc_terms = {'subject': '0 + C(subject)', 'channel': '0 + C(channel)'}
    if data['fold'].nunique() > 1:
        vc_terms['fold'] = '0 + C(fold)'

    model = smf.mixedlm('r ~ 1', data, groups=data['_grp'], vc_formula=vc_terms)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = model.fit(reml=True)

    # statsmodels does not preserve vc_formula's dict order in result.vcomp --
    # model.exog_vc.names is the authoritative order to zip against.
    vc_names = list(getattr(model.exog_vc, 'names', vc_terms.keys()))
    assert len(vc_names) == len(result.vcomp), \
        f"variance_components: {len(vc_names)} vc names vs {len(result.vcomp)} vcomp estimates"
    variances = dict(zip(vc_names, result.vcomp))
    variances['residual'] = result.scale
    total = sum(variances.values())

    out = {f'{name}_var': val for name, val in variances.items()}
    out.update({f'pct_{name}': (val / total * 100 if total > 0 else np.nan)
                for name, val in variances.items()})
    out['n_rows'] = len(data)
    out['has_fold_component'] = 'fold' in vc_terms
    out['converged'] = result.converged
    return out


ICC_TYPE = 'ICC(C,k)'


def icc_subject_reliability(df_subset):
    """ICC(C,k) (consistency, averaged-over-raters form) for subject-level
    consistency across channels, on a channel-level df_subset. ICC(C,k) is
    the right variant here: the same 64 channels are used for every subject
    (not a random sample of raters drawn per subject, which would call for
    the "A"/agreement form), and we want the reliability of the *mean over
    all 64 channels*, which is exactly what subj_r's per-subject r already
    is. High ICC(C,k) means a subject's goodness/badness is a real, stable
    effect across channels; low ICC(C,k) means the per-channel r is mostly
    noise and a good/bad subject ranking shouldn't be trusted at face value.

    `df_subset` is pooled to one row per (subject, channel) internally
    (fold-averaged first, for paradigms where a subject appears in multiple
    folds, e.g. paradigm2 -- matching build_subj_r's own fold-pooling).

    Returns (icc, ci95, pval). Requires `pingouin`.
    """
    import pingouin as pg

    pooled = df_subset.groupby(['subject', 'channel'], observed=True)['r'].mean().reset_index()
    icc_df = pg.intraclass_corr(data=pooled, targets='subject', raters='channel', ratings='r')
    row = icc_df[icc_df['Type'] == ICC_TYPE].iloc[0]
    return row['ICC'], row['CI95'], row['pval']


def plot_generalization_boxplots(subj_r, model_variants=MODEL_VARIANTS, paradigm_order=PARADIGM_ORDER,
                                  paradigm_labels=PARADIGM_LABELS, feature_sets=FEATURE_SETS, seed=0):
    """Paper Figure 1 (§4.2): one panel per model_variant, paradigms on the
    x-axis ordered easy -> hard, subject-level mean r on the y-axis, boxplots
    split/colored by feature_set with individual subject points jittered on
    top. Returns the Figure.
    """
    colors = {'acoustic': '#4C72B0', 'acoustic_and_surprisal': '#DD8452'}
    fig, axes = plt.subplots(1, len(model_variants), figsize=(6 * len(model_variants), 5), sharey=True)
    if len(model_variants) == 1:
        axes = [axes]
    width = 0.35
    rng = np.random.default_rng(seed)
    for ax, variant in zip(axes, model_variants):
        vdf = subj_r[subj_r['model_variant'] == variant]
        for i, paradigm in enumerate(paradigm_order):
            for j, fs in enumerate(feature_sets):
                data = vdf[(vdf['paradigm'] == paradigm) & (vdf['feature_set'] == fs)]['r'].dropna().values
                if len(data) == 0:
                    continue
                pos = i + (j - 0.5) * width
                bp = ax.boxplot(data, positions=[pos], widths=width * 0.9, patch_artist=True, showfliers=False)
                for box in bp['boxes']:
                    box.set_facecolor(colors[fs])
                    box.set_alpha(0.6)
                jitter = rng.uniform(-0.05, 0.05, len(data))
                ax.scatter(np.full(len(data), pos) + jitter, data, s=12, color=colors[fs],
                           edgecolor='k', linewidth=0.3, zorder=3)
        ax.set_xticks(range(len(paradigm_order)))
        ax.set_xticklabels([paradigm_labels[p] for p in paradigm_order])
        ax.axhline(0, color='gray', lw=0.8, ls='--')
        ax.set_title(format_model_name(variant))
        ax.set_xlabel("paradigm (easy → hard)")
    axes[0].set_ylabel("subject-level mean r")
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=colors[fs], alpha=0.6, label=fs) for fs in feature_sets]
    axes[-1].legend(handles=handles, loc='upper left')
    plt.tight_layout()
    return fig


def plot_ordered_generalization_line_plot(subj_r, model_variants=MODEL_VARIANTS, paradigm_order=PARADIGM_ORDER,
                                           paradigm_labels=PARADIGM_LABELS, feature_sets=FEATURE_SETS,
                                           p4_significance=None):
    """Companion to `plot_generalization_boxplots`: same underlying subj_r /
    paradigm structure, but one line per model_variant (tracking mean r
    across the paradigm difficulty gradient) instead of one boxplot panel
    per model_variant -- a more concise view for seeing at a glance (1)
    which models perform best overall, (2) that performance stays above the
    null baseline even at the hardest paradigm, and (3) that it stays below
    the paradigm-1 memorization ceiling.

    One subplot per feature_set (sharey=True, mirroring
    plot_generalization_boxplots' panel/figsize pattern), paradigms on the
    x-axis in `paradigm_order`/`paradigm_labels`. Each model_variant's line
    uses a fixed color from MODEL_VARIANT_COLORS (keyed by name, so the same
    model is the same color in both panels) and is direct-labeled at the
    right edge of the last panel instead of using a legend. A paradigm with
    no data for a given (variant, feature_set) leaves a genuine gap in that
    line -- it is NOT interpolated across (built via a NaN-padded array,
    which matplotlib's `plot` naturally breaks the line at).

    `p4_significance`, if given, marks each model's paradigm-4 point hollow
    (white face, thicker colored edge) plus a small "n.s. (p=...)" label
    when Paradigm 4 (matched n, vs. null) is NOT significant -- see
    `paradigm4_vs_null_pvalues` for how to build it. It's a DataFrame with
    columns ['model_variant', 'feature_set', 'p_value'] (that function's
    return shape), or a plain dict keyed by (model_variant, feature_set) ->
    p_value. If `p4_significance` is None (default), every paradigm-4 point
    is left as a plain filled marker and significance is simply not shown --
    # TODO: wire up p4_significance (e.g. via paradigm4_vs_null_pvalues(subj_r))
    # once a caller wants the significance markers; not auto-computed here
    # so this function stays a pure plot of `subj_r` with no dependency on
    # re-deriving the matched-n subsample.

    Returns the Figure (does not call plt.show()).
    """
    if isinstance(p4_significance, pd.DataFrame):
        p4_lookup = {(row.model_variant, row.feature_set): row.p_value
                     for row in p4_significance.itertuples()}
    elif p4_significance is not None:
        p4_lookup = dict(p4_significance)
    else:
        p4_lookup = {}

    # Paradigm-4's position in paradigm_order -- found by its PARADIGM_LABELS
    # label ('paradigm4') rather than hardcoding the full key name, so this
    # keeps working if PARADIGM_ORDER's key strings ever change.
    p4_key = next((p for p in paradigm_order if paradigm_labels.get(p) == 'paradigm4'), None)
    p4_idx = paradigm_order.index(p4_key) if p4_key is not None else None

    fig, axes = plt.subplots(1, len(feature_sets), figsize=(7 * len(feature_sets), 6), sharey=True)
    if len(feature_sets) == 1:
        axes = [axes]

    x = np.arange(len(paradigm_order))
    for panel_idx, (ax, fs) in enumerate(zip(axes, feature_sets)):
        for variant in model_variants:
            color = MODEL_VARIANT_COLORS.get(variant, 'gray')
            vdf = subj_r[(subj_r['model_variant'] == variant) & (subj_r['feature_set'] == fs)]
            # Mean over every available subject per paradigm -- deliberately
            # the FULL subject set (n=20 where available), not the
            # null-matched subsample p4_significance's p-value is computed
            # over. The line position and the paradigm-4 significance marker
            # are two different quantities on purpose: don't "fix" this into
            # a single matched-n mean later.
            means = vdf.groupby('paradigm', observed=True)['r'].mean()
            y = np.array([means.get(p, np.nan) for p in paradigm_order])
            if np.all(np.isnan(y)):
                continue

            ax.plot(x, y, marker='o', color=color, linewidth=2, markersize=6, zorder=3)

            if p4_idx is not None and not np.isnan(y[p4_idx]):
                p_val = p4_lookup.get((variant, fs))
                if p_val is not None and p_val >= 0.05:
                    ax.scatter([p4_idx], [y[p4_idx]], s=70, facecolor='white', edgecolor=color,
                               linewidths=2.2, zorder=4)
                    ax.annotate(f'n.s. (p={p_val:.2f})', xy=(p4_idx, y[p4_idx]),
                                xytext=(p4_idx + 0.12, y[p4_idx]), fontsize=7, color=color,
                                va='center', ha='left', zorder=5)
                # else: significant (or unknown, p4_lookup empty) -- leave the
                # plain filled marker from the line above as-is.

        ax.set_xticks(x)
        ax.set_xticklabels([paradigm_labels[p] for p in paradigm_order])
        ax.axhline(0, color='gray', lw=0.8, ls='--')
        ax.set_title(format_feature_set_name(fs))
        ax.set_xlabel("paradigm (easy → hard)")
    axes[0].set_ylabel("subject-level mean r")

    # Direct-label the last panel: format_model_name(variant) at the y-value
    # of that model's own rightmost plotted point in this panel's
    # feature_set, colored to match its line, instead of a legend.
    last_ax = axes[-1]
    last_fs = feature_sets[-1]
    label_targets = []  # (variant, y_val)
    for variant in model_variants:
        vdf = subj_r[(subj_r['model_variant'] == variant) & (subj_r['feature_set'] == last_fs)]
        means = vdf.groupby('paradigm', observed=True)['r'].mean()
        present = [p for p in paradigm_order if p in means.index]
        if present:
            label_targets.append((variant, means[present[-1]]))

    if label_targets:
        x_label = len(paradigm_order) - 1 + 0.15
        last_ax.set_xlim(last_ax.get_xlim()[0], len(paradigm_order) - 1 + 2.2)  # room for labels

        # 12pt is a rendering unit, not a data unit -- do the greedy min-gap
        # decluttering in pixel space via transData, then convert the
        # adjusted positions back to data coords for placement.
        fig.canvas.draw()
        min_gap_px = 12
        order = sorted(range(len(label_targets)), key=lambda i: label_targets[i][1])
        px_y = [last_ax.transData.transform((x_label, label_targets[i][1]))[1] for i in order]
        for k in range(1, len(px_y)):
            if px_y[k] - px_y[k - 1] < min_gap_px:
                px_y[k] = px_y[k - 1] + min_gap_px

        inv = last_ax.transData.inverted()
        for k, i in enumerate(order):
            variant, _true_y = label_targets[i]
            _, y_data = inv.transform((x_label, px_y[k]))
            last_ax.text(x_label, y_data, format_model_name(variant),
                         color=MODEL_VARIANT_COLORS.get(variant, 'gray'),
                         fontsize=9, fontweight='bold', va='center', ha='left')

    plt.tight_layout()
    return fig


def plot_null_and_memorization_gaps(subj_r, model_variants=MODEL_VARIANTS, feature_sets=FEATURE_SETS):
    """Paper Figure 2 (§4.3): a slope-graph with three connected points per
    (model_variant, feature_set) -- null-baseline mean r -> Paradigm 4
    (across-subject, across-stimulus) mean r -> Paradigm 1 (memorization
    ceiling) mean r -- so the null-baseline gap and the memorization gap read
    as two segment lengths on one compact axis. This is the paper's own
    recommended option (a) over a grouped-bar-of-gaps or reusing Figure 1's
    boxplot panels (§4.3 "Open design question").

    Each line is computed over only the subjects common to all three stages
    (an intersection, not null's matched-n=10 unioned with paradigm1's
    full-n=20), so the two gap segments on one line are directly comparable
    to each other rather than mixing subject sets partway through.

    Returns (fig, gap_df) -- gap_df has one row per (model_variant,
    feature_set) with the three stage means, n_subjects used, and the two
    gap magnitudes, for a companion table/caption.
    """
    stages = ['null_baseline', 'paradigm4_across_subject_across_stimulus', 'paradigm1_memorization_ceiling']
    stage_labels = ['null', 'paradigm4\n(matched)', 'paradigm1\n(ceiling)']
    fs_linestyle = {'acoustic': '--', 'acoustic_and_surprisal': '-'}
    variant_colors = plt.cm.tab10(np.linspace(0, 1, max(len(model_variants), 2)))

    fig, ax = plt.subplots(figsize=(7, 6))
    rows = []
    for variant, color in zip(model_variants, variant_colors):
        for fs in feature_sets:
            series = [subj_series(subj_r, st, variant, fs) for st in stages]
            if any(s.empty for s in series):
                continue
            common = sorted(set.intersection(*(set(s.index) for s in series)))
            if not common:
                continue
            means = [s.loc[common].mean() for s in series]
            ax.plot(range(3), means, marker='o', color=color, linestyle=fs_linestyle[fs],
                    label=f'{format_model_name(variant)} ({fs})', linewidth=2, markersize=6)
            rows.append({
                'model_variant': variant, 'feature_set': fs, 'n_subjects': len(common),
                'null_r': means[0], 'paradigm4_r': means[1], 'paradigm1_r': means[2],
                'null_baseline_gap': means[1] - means[0], 'memorization_gap': means[2] - means[1],
            })

    ax.set_xticks(range(3))
    ax.set_xticklabels(stage_labels)
    ax.axhline(0, color='gray', lw=0.8, ls='--', alpha=0.5)
    ax.set_ylabel('Subject-level mean r (channel-averaged)')
    ax.set_title('Null-baseline gap and memorization gap, per model / feature set')
    ax.legend(fontsize=8, loc='upper left', bbox_to_anchor=(1.02, 1))
    plt.tight_layout()

    gap_df = pd.DataFrame(rows)
    return fig, gap_df


def build_main_results_table(subj_r, di_liberto_df, model_variants=MODEL_VARIANTS, feature_sets=FEATURE_SETS):
    """Paper Table 1a / 1b (§4.1): one row per model_variant, columns = the
    Di Liberto-replication mean r (per-subject LOOCV, from
    `analyze_results.combine_model_results`'s output over results/baselines
    -- pass as `di_liberto_df`, with columns including 'model', 'feature_set',
    'subject', 'r'), the null-baseline mean r, Paradigm 1-4 mean r, Paradigm 4
    at the null-matched n, and the permutation p-value for Paradigm 4
    (matched) vs. null.

    Returns {feature_set: DataFrame}, matching the paper's Table 1a
    (acoustic_and_surprisal) / 1b (acoustic) split. A model_variant with no
    data for a given column is left as NaN (e.g. conv_linear before its
    Di Liberto-replication pkls have been rerun into results/baselines, or
    any variant with no null_baseline run on disk yet) rather than raising,
    so the table can be built and inspected incrementally as runs land.
    """
    tables = {}
    for fs in feature_sets:
        rows = []
        for variant in model_variants:
            row = {'Model': variant}

            dl_sub = di_liberto_df[(di_liberto_df['model'] == variant) & (di_liberto_df['feature_set'] == fs)]
            row['Di Liberto replication (mean r)'] = (
                dl_sub.groupby('subject')['r'].mean().mean() if len(dl_sub) else np.nan)

            null_s = subj_series(subj_r, 'null_baseline', variant, fs)
            p1_s = subj_series(subj_r, 'paradigm1_memorization_ceiling', variant, fs)
            p2_s = subj_series(subj_r, 'paradigm2_within_subject_across_stimulus', variant, fs)
            p3_s = subj_series(subj_r, 'paradigm3_across_subject_within_stimulus', variant, fs)
            p4_s = subj_series(subj_r, 'paradigm4_across_subject_across_stimulus', variant, fs)

            row['Null baseline (mean r)'] = null_s.mean() if len(null_s) else np.nan
            row['Paradigm 1 (memorization ceiling)'] = p1_s.mean() if len(p1_s) else np.nan
            row['Paradigm 2 (within-subj, across-stim)'] = p2_s.mean() if len(p2_s) else np.nan
            row['Paradigm 3 (across-subj, within-stim)'] = p3_s.mean() if len(p3_s) else np.nan
            row['Paradigm 4 (full, n=20)'] = p4_s.mean() if len(p4_s) else np.nan

            matched_r, matched_n_row, p_val = paradigm4_vs_null_matched(subj_r, variant, fs)
            row['_matched_r'] = matched_r
            row['_matched_n'] = matched_n_row
            row['p (Paradigm 4 vs. null, matched n)'] = p_val

            rows.append(row)

        # Matched n is fixed by the null-baseline subject set, so it's the same
        # for every variant that has any null-baseline data at all -- take the
        # max over variants (0 for a variant with no null-baseline pkls yet,
        # e.g. boosting) so the column name mirrors 'Paradigm 4 (full, n=20)'
        # instead of embedding a per-row n (which produced a separate,
        # always-empty column for any variant with zero overlap).
        matched_n = max((row['_matched_n'] for row in rows), default=0)
        for row in rows:
            row[f'Paradigm 4 (matched, n={matched_n})'] = row.pop('_matched_r')
            del row['_matched_n']
        tables[fs] = pd.DataFrame(rows).round(4)
    return tables


def variance_decomposition_table(combined_holdout_df, paradigm_order=PARADIGM_ORDER,
                                  model_variants=MODEL_VARIANTS, feature_sets=FEATURE_SETS):
    """Paper Appendix "ICC / variance decomposition" (part 1): runs
    `variance_components` over every (paradigm, model_variant, feature_set)
    slice of the channel-level `combined_holdout_df` (must already carry a
    `model_variant` column -- see `build_subj_r`, or map it the same way).
    Returns a DataFrame with one row per combo; a combo with no data is
    skipped, and a fit that raises (e.g. a degenerate slice) is skipped with
    a printed warning rather than aborting the whole table.
    """
    if 'model_variant' not in combined_holdout_df.columns:
        combined_holdout_df = combined_holdout_df.copy()
        combined_holdout_df['model_variant'] = combined_holdout_df['model_tag'].map(MODEL_TAG_TO_VARIANT)

    rows = []
    for paradigm in paradigm_order:
        for variant in model_variants:
            for fs in feature_sets:
                subset = combined_holdout_df[
                    (combined_holdout_df['paradigm'] == paradigm)
                    & (combined_holdout_df['model_variant'] == variant)
                    & (combined_holdout_df['feature_set'] == fs)
                ]
                if subset.empty:
                    continue
                try:
                    vc = variance_components(subset)
                except Exception as e:
                    print(f"[variance_components] skipped {paradigm}/{variant}/{fs}: {e}")
                    continue
                rows.append({'paradigm': PARADIGM_LABELS.get(paradigm, paradigm), 'model_variant': variant,
                             'feature_set': fs, **vc})
    return pd.DataFrame(rows)


def icc_table(combined_holdout_df, paradigm_order=PARADIGM_ORDER, model_variants=MODEL_VARIANTS,
              feature_sets=FEATURE_SETS):
    """Paper Appendix "ICC / variance decomposition" (part 2): runs
    `icc_subject_reliability` over every (paradigm, model_variant,
    feature_set) slice, same combo-skipping behavior as
    `variance_decomposition_table`. Requires `pingouin`.
    """
    if 'model_variant' not in combined_holdout_df.columns:
        combined_holdout_df = combined_holdout_df.copy()
        combined_holdout_df['model_variant'] = combined_holdout_df['model_tag'].map(MODEL_TAG_TO_VARIANT)

    rows = []
    for paradigm in paradigm_order:
        for variant in model_variants:
            for fs in feature_sets:
                subset = combined_holdout_df[
                    (combined_holdout_df['paradigm'] == paradigm)
                    & (combined_holdout_df['model_variant'] == variant)
                    & (combined_holdout_df['feature_set'] == fs)
                ]
                if subset.empty:
                    continue
                try:
                    icc, ci95, pval = icc_subject_reliability(subset)
                except Exception as e:
                    print(f"[ICC] skipped {paradigm}/{variant}/{fs}: {e}")
                    continue
                rows.append({'paradigm': PARADIGM_LABELS.get(paradigm, paradigm), 'model_variant': variant,
                             'feature_set': fs, ICC_TYPE: icc, 'CI95': ci95, 'p': pval})
    return pd.DataFrame(rows).round(3)


def musician_breakdown(subj_r, paradigms=('null_baseline', 'paradigm3_across_subject_within_stimulus',
                                           'paradigm4_across_subject_across_stimulus'),
                        model_variants=MODEL_VARIANTS, feature_sets=FEATURE_SETS):
    """Paper §5.3 / Appendix "Musician/non-musician table": descriptive
    mean/std/count of subj_r by (paradigm, model_variant, feature_set,
    subject_type), plus an independent t-test (musician vs. non-musician)
    per (paradigm, model_variant, feature_set) cell for `paradigms` (default:
    the three paradigms balanced by design on subject_type, per §3.5/§5.4 --
    null_baseline, paradigm3, paradigm4; paradigms 1/2 include every subject
    in every fold so a musician/non-musician split there isn't the balanced
    comparison the paper's design guarantees).

    Returns (descriptive_df, ttest_df).
    """
    descriptive_df = (
        subj_r.groupby(['paradigm', 'model_variant', 'feature_set', 'subject_type'], observed=True)['r']
        .agg(['mean', 'std', 'count'])
        .round(4)
    )

    rows = []
    for paradigm in paradigms:
        for variant in model_variants:
            for fs in feature_sets:
                sub = subj_r[(subj_r['paradigm'] == paradigm) & (subj_r['model_variant'] == variant)
                              & (subj_r['feature_set'] == fs)]
                mus = sub[sub['subject_type'] == 'Musician']['r'].values
                non = sub[sub['subject_type'] == 'Non-musician']['r'].values
                if len(mus) < 2 or len(non) < 2:
                    continue
                t, p = sstats.ttest_ind(mus, non)
                rows.append({
                    'paradigm': PARADIGM_LABELS.get(paradigm, paradigm), 'model_variant': variant,
                    'feature_set': fs, 'n_musician': len(mus), 'n_non_musician': len(non),
                    'musician_mean': mus.mean(), 'non_musician_mean': non.mean(),
                    't': t, 'p': p,
                })
    ttest_df = pd.DataFrame(rows).round(4)
    return descriptive_df, ttest_df


def paired_variant_comparisons(subj_r, model_variants=MODEL_VARIANTS, feature_sets=FEATURE_SETS,
                                paradigm_order=PARADIGM_ORDER, out_path=None):
    """For each subject, within a fixed (paradigm, feature_set), pair every
    combination of `model_variants` two at a time and compute a paired
    t-test + sign-flip permutation test + 95% bootstrap CI on the mean diff
    (variant_b - variant_a), across every paradigm in `paradigm_order` except
    'null_baseline' (excluded since which variant it covers depends on each
    architecture's own null-baseline default -- see model_registry.py).

    Returns the long-format per-subject DataFrame (one row per subject per
    compared pair); also saves it to `out_path` if given (paper
    §Appendix references `generalization_holdout/results/paired_by_subject.csv`).
    """
    subject_type_lookup = subj_r.drop_duplicates('subject').set_index('subject')['subject_type']
    comparison_paradigms = [p for p in paradigm_order if p != 'null_baseline']

    rows = []
    for paradigm in comparison_paradigms:
        for fs in feature_sets:
            for variant_a, variant_b in itertools.combinations(model_variants, 2):
                a = subj_series(subj_r, paradigm, variant_a, fs)
                b = subj_series(subj_r, paradigm, variant_b, fs)
                common = sorted(set(a.index) & set(b.index))
                if len(common) < 2:
                    continue
                a_vals, b_vals = a.loc[common].values, b.loc[common].values

                _, p_perm = permutation_test(a_vals, b_vals)
                t_stat, p_ttest = sstats.ttest_rel(b_vals, a_vals)
                ci_lo, ci_hi = bootstrap_ci_diff(b_vals, a_vals)

                for subj, a_r, b_r in zip(common, a_vals, b_vals):
                    rows.append({
                        'paradigm': paradigm, 'feature_set': fs, 'subject': subj,
                        'subject_type': subject_type_lookup.get(subj),
                        'variant_a': variant_a, 'variant_b': variant_b,
                        'variant_a_r': a_r, 'variant_b_r': b_r, 'diff': b_r - a_r,
                        'ci_lower': ci_lo, 'ci_upper': ci_hi,
                        'p_ttest': p_ttest, 'p_permutation': p_perm,
                        'n_subjects': len(common),
                    })

    paired_df = pd.DataFrame(rows)
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        paired_df.to_csv(out_path, index=False)
    return paired_df


if __name__ == '__main__':
    df = combine_holdout_results()
    print(f"Loaded {len(df)} rows from {df['file_path'].nunique()} pickles under {BASE_RESULTS_DIR}")
    print(df.groupby(['paradigm', 'model_tag', 'feature_set'])['r']
          .agg(['mean', 'std', 'count']).round(4).to_string())
    verify_combine_holdout_results(df)
