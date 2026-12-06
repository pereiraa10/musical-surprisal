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
from matplotlib.lines import Line2D
from scipy import stats as sstats
from statsmodels.stats.multitest import fdrcorrection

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
from model_names import format_model_name, format_feature_set_name, is_linear_model, format_paradigm_name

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
    # 'paradigm1_memorization_ceiling',
]
# Short internal codes, kept only for cheap identifier-matching (see
# plot_ordered_generalization_line_plot's p4_key lookup below) and for
# backwards-compatible imports (paper_figures.ipynb). Plots/tables display
# formal titles via model_names.format_paradigm_name instead -- see
# model_names.PARADIGM_DISPLAY_NAMES for the editable mapping.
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
# acoustic/acoustic_and_surprisal color dict in plot_generalization_boxplots,
# which encodes feature_set, not model identity. Covers every label in MODEL_SPECS_FOR_ANALYSIS, including
# 'sklearn_ridge'/'conv_separable' which aren't in the default MODEL_VARIANTS.
#
# Colors are grouped by linear vs. non-linear family (model_names.
# is_linear_model/MODEL_CATEGORY), echoing the steelblue/darkorange used for
# the acoustic/full feature sets and the linear/non-linear background bands
# in analyze_results.plot_model_comparison's Figure 3 dumbbell chart: every
# linear model gets a shade of blue, every non-linear model a shade of
# orange (darkest = best acoustic-only performer, from that same figure's
# ranking), so the family split reads at a glance here too. Sampled from
# ColorBrewer's Blues/Oranges ramps; 'conv_separable' is excluded from both
# families (see MODEL_VARIANTS comment above) and keeps a neutral gray.
#
# Chosen to survive black-and-white printing. The shades within each family
# are spaced by *relative luminance*, not just by hue, so the palette still
# carries model identity once a printer converts it to greyscale: the eight
# models land on eight distinct greys spanning 0.03..0.49, and no two models
# in the same family are closer than 0.09. (The previous palette put
# 'boosting' at 0.140 and 'conv_simple' at 0.143 -- literally the same grey --
# and crammed five of the eight into 0.02..0.19.) The two families interleave
# on that scale, so a blue and an orange can still land close together in
# greyscale, which is fine for the marker-per-row layouts this table serves.
# A figure that draws all eight as overlapping lines needs hues that are
# independent rather than family-grouped -- see analyze_results.
# _ALIGNMENT_MODEL_COLORS, which is built for exactly that and is deliberately
# separate from this one.
MODEL_VARIANT_COLORS = {
    # -- linear family: shades of blue (dark -> light) --
    'mne_ridge': "#08306b",       # greyscale luminance 0.032
    'boosting': "#2171b5",        # 0.155
    'sklearn_ridge': "#4292c6",   # 0.258
    'conv_linear': "#59b7e0",     # 0.414
    # -- non-linear family: shades of orange (dark -> light) --
    'conv_nonlinear': "#7f2704",      # 0.060
    'conv_simple': "#d94801",         # 0.194
    'transformer_attn': "#f16913",    # 0.289
    'transformer_simple': "#e8b12a",  # 0.488
    # -- unclassified (ablation, not one of the 5 compared architectures) --
    'conv_separable': '#7f7f7f',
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
    `paradigm` column and rows restricted to `model_variants` and to the
    paradigms listed in PARADIGM_ORDER -- a paradigm present on disk but not
    listed there is dropped outright, not just left uncategorized.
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

    # PARADIGM_ORDER is the single switch for which paradigms this module
    # analyzes at all: anything on disk but not listed there (e.g.
    # 'paradigm1_memorization_ceiling', run but deliberately left out of the
    # paper) is dropped here, so no downstream plot/table/stat can pick it
    # up. Dropping is deliberate -- the pd.Categorical below would otherwise
    # coerce those rows' paradigm to NaN and carry them silently, where
    # anything that doesn't happen to group with observed=True/dropna would
    # still see them.
    unlisted = sorted(set(subj_r['paradigm'].unique()) - set(PARADIGM_ORDER))
    if unlisted:
        n_dropped = int(subj_r['paradigm'].isin(unlisted).sum())
        print(f"[info] {n_dropped} row(s) dropped: paradigm(s) not in PARADIGM_ORDER: {unlisted}")
        subj_r = subj_r[~subj_r['paradigm'].isin(unlisted)]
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


def _sig_label(p_val):
    return '***' if p_val < 0.001 else '**' if p_val < 0.01 else '*' if p_val < 0.05 else 'ns'


def compute_linearity_pvalues_by_paradigm(subj_r, model_variants=MODEL_VARIANTS,
                                           paradigm_order=PARADIGM_ORDER, feature_sets=FEATURE_SETS,
                                           n_permutations=10000):
    """Paired permutation-test p-value for every (paradigm, feature_set,
    non-linear model, linear model) combination among `model_variants` --
    does each non-linear model beat each linear model at each point along
    the generalization difficulty gradient? Mirrors
    analyze_results.compute_linearity_pvalues's acoustic-only comparison
    (the Figure 3 dumbbell chart), extended across all of this figure's
    paradigms and both feature_sets.

    Linear/non-linear split comes from model_names.is_linear_model. Pairing
    is by subject (`subj_series`), using only subjects present for both
    models at that (paradigm, feature_set); a combination with fewer than 2
    common subjects is omitted. FDR correction (Benjamini-Hochberg) is
    applied jointly across every surviving combination -- one family for
    the whole figure (all paradigms x both feature_sets), not per-panel or
    per-paradigm -- so the reported significance already accounts for
    testing this many comparisons at once.

    'null_baseline' is excluded from `paradigm_order` before comparing, same
    as -- and for the same reason as -- `paired_variant_comparisons`: each
    architecture defines its own null-baseline condition (see
    model_registry.py), so two different models' 'null_baseline' rows are
    not the same experiment the way they are at every other paradigm, and a
    paired test across them wouldn't mean what it means everywhere else in
    this table.

    Returns a long-format DataFrame with columns ['paradigm', 'feature_set',
    'nonlinear_variant', 'linear_variant', 'n', 'mean_diff', 'p_raw',
    'p_fdr'] (mean_diff = nonlinear mean - linear mean, so positive means
    the non-linear model scored higher), or an empty DataFrame with those
    columns if nothing had >=2 paired subjects anywhere.
    """
    nonlinear_variants = [v for v in model_variants if not is_linear_model(v)]
    linear_variants = [v for v in model_variants if is_linear_model(v)]
    comparison_paradigms = [p for p in paradigm_order if p != 'null_baseline']

    rows = []
    for paradigm in comparison_paradigms:
        for fs in feature_sets:
            for nl in nonlinear_variants:
                nl_s = subj_series(subj_r, paradigm, nl, fs)
                for lin in linear_variants:
                    lin_s = subj_series(subj_r, paradigm, lin, fs)
                    common = sorted(set(nl_s.index) & set(lin_s.index))
                    if len(common) < 2:
                        continue
                    mean_diff, p_val = permutation_test(
                        lin_s.loc[common].values, nl_s.loc[common].values, n_permutations=n_permutations)
                    rows.append({'paradigm': paradigm, 'feature_set': fs,
                                 'nonlinear_variant': nl, 'linear_variant': lin,
                                 'n': len(common), 'mean_diff': mean_diff, 'p_raw': p_val})

    columns = ['paradigm', 'feature_set', 'nonlinear_variant', 'linear_variant', 'n', 'mean_diff', 'p_raw', 'p_fdr']
    if not rows:
        return pd.DataFrame(columns=columns)

    result = pd.DataFrame(rows)
    _, result['p_fdr'] = fdrcorrection(result['p_raw'].values)
    return result[columns]


def format_linearity_pvalue_table_by_paradigm(linearity_pvalues, feature_set, paradigm_order=PARADIGM_ORDER):
    """One feature_set's slice of `compute_linearity_pvalues_by_paradigm`'s
    long-format output, reshaped into a display-ready (paradigm, non-linear
    model) x linear model grid of 'p=... sig (Δr=...)' strings -- the same
    display convention as analyze_results.format_linearity_pvalue_table,
    extended with a paradigm row level. For `display()` only; formal
    model/paradigm names (model_names.format_model_name /
    format_paradigm_name) substituted for the underlying model_variant/
    paradigm identifiers, in `paradigm_order`'s order (not alphabetical).
    """
    sub = linearity_pvalues[linearity_pvalues['feature_set'] == feature_set]
    linear_variants = list(dict.fromkeys(sub['linear_variant']))
    nonlinear_variants = list(dict.fromkeys(sub['nonlinear_variant']))
    present_paradigms = [p for p in paradigm_order if p in set(sub['paradigm'])]

    index = pd.MultiIndex.from_tuples(
        [(format_paradigm_name(p), format_model_name(nl)) for p in present_paradigms for nl in nonlinear_variants],
        names=['Paradigm', 'Non-linear model'])
    out = pd.DataFrame(index=index, columns=[format_model_name(v) for v in linear_variants])
    out.columns.name = 'vs. Linear model'

    for row in sub.itertuples():
        sig = _sig_label(row.p_fdr)
        out.loc[(format_paradigm_name(row.paradigm), format_model_name(row.nonlinear_variant)),
                format_model_name(row.linear_variant)] = f'p={row.p_fdr:.3f} {sig} (Δr={row.mean_diff:+.4f})'
    return out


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
                                  feature_sets=FEATURE_SETS, seed=0):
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
        ax.set_xticklabels([format_paradigm_name(p) for p in paradigm_order], rotation=25, ha='right')
        ax.axhline(0, color='gray', lw=0.8, ls='--')
        ax.set_title(format_model_name(variant))
        ax.set_xlabel("paradigm (easy → hard)")
    axes[0].set_ylabel("subject-level mean r")
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=colors[fs], alpha=0.6, label=fs) for fs in feature_sets]
    axes[-1].legend(handles=handles, loc='upper left')
    plt.tight_layout()
    return fig


def plot_ordered_generalization_line_plot(subj_r, model_variants=MODEL_VARIANTS, paradigm_order=PARADIGM_ORDER,
                                           feature_sets=FEATURE_SETS,
                                           p4_significance=None, linearity_pvalues=None,
                                           linearity_label_gap=76):
    """Companion to `plot_generalization_boxplots`: same underlying subj_r /
    paradigm structure, but one line per model_variant (tracking mean r
    across the paradigm difficulty gradient) instead of one boxplot panel
    per model_variant -- a more concise view for seeing at a glance (1)
    which models perform best overall and (2) that performance stays above
    the null baseline even at the hardest paradigm.

    One subplot per feature_set (sharey=True, mirroring
    plot_generalization_boxplots' panel/figsize pattern), paradigms on the
    x-axis in `paradigm_order`, labeled with their formal titles
    (model_names.format_paradigm_name). Each model_variant's line
    uses a fixed color from MODEL_VARIANT_COLORS (keyed by name, so the same
    model is the same color in both panels), with a single legend (model name
    -> color) in the bottom-right corner of the last panel. A paradigm with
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
    is left as a plain filled marker and significance is simply not shown.
    Not auto-computed here -- this function stays a pure plot of `subj_r`
    with no dependency on re-deriving the matched-n subsample; callers that
    want the markers pass `paradigm4_vs_null_pvalues(subj_r)` explicitly
    (see paper_figures.ipynb).

    `linearity_pvalues`, if given (a DataFrame from
    `compute_linearity_pvalues_by_paradigm`), adds a small 'k/n' label to
    the left of each non-linear model's Paradigm-4 point (offset
    `linearity_label_gap` points, in the model's own color): how many of
    the linear models in `model_variants` it beats significantly (p_fdr <
    0.05, and scores higher) at that (paradigm4, feature_set). This is a
    one-point summary of a much larger comparison -- every paradigm x model
    pair, not just paradigm 4 -- so the full detail belongs in a table
    built via `format_linearity_pvalue_table_by_paradigm`, not read off the
    chart. Linear models never get this label (the comparison is
    directional: non-linear vs. linear). If None (default), no such label
    is drawn.

    `linearity_label_gap` is the horizontal offset (in points, i.e. a fixed
    screen distance independent of the y-axis scale) placing that label to
    the left of its point -- increase it if labels for closely-spaced lines
    still overlap, decrease it if the label reads as detached from its
    point.

    Y-axis label is plain "Mean r" -- deliberately matching
    analyze_results.plot_model_comparison's axis label, since both are the
    same statistic (per-channel r on concatenated held-out predictions,
    averaged over channels/subjects) and so ARE numerically comparable. What
    differs between the two figures is the split the r is computed over:
    plot_model_comparison uses leave-one-trial-out cross-validation within a
    subject's own session, while this figure uses generalization to
    held-out subjects/stimuli (paradigms 1-4) -- that distinction belongs in
    the caption/text, not the axis label.

    Returns the Figure (does not call plt.show()).
    """
    if isinstance(p4_significance, pd.DataFrame):
        p4_lookup = {(row.model_variant, row.feature_set): row.p_value
                     for row in p4_significance.itertuples()}
    elif p4_significance is not None:
        p4_lookup = dict(p4_significance)
    else:
        p4_lookup = {}

    linearity_lookup = {}  # (paradigm, feature_set, nonlinear_variant) -> (k_significant, n_linear_total)
    if linearity_pvalues is not None:
        for (paradigm, fs, nl), grp in linearity_pvalues.groupby(['paradigm', 'feature_set', 'nonlinear_variant']):
            k = ((grp['p_fdr'] < 0.05) & (grp['mean_diff'] > 0)).sum()
            linearity_lookup[(paradigm, fs, nl)] = (k, len(grp))

    # Paradigm-4's position in paradigm_order -- found via PARADIGM_LABELS'
    # short code ('paradigm4') rather than hardcoding the full identifier
    # string, so this keeps working if PARADIGM_ORDER's key strings ever
    # change. Deliberately not matched against the formal display title
    # (model_names.format_paradigm_name), which is free-text and may not
    # contain the literal word "paradigm4".
    p4_key = next((p for p in paradigm_order if PARADIGM_LABELS.get(p) == 'paradigm4'), None)
    p4_idx = paradigm_order.index(p4_key) if p4_key is not None else None

    fig, axes = plt.subplots(1, len(feature_sets), figsize=(7 * len(feature_sets), 6), sharey=True)
    if len(feature_sets) == 1:
        axes = [axes]

    x = np.arange(len(paradigm_order))
    plotted_variants = set()  # tracks which variants got a line in ANY panel, for the legend below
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
            plotted_variants.add(variant)

            ax.plot(x, y, marker='o', color=color, linewidth=2, markersize=6, zorder=3)

            if p4_idx is not None and not np.isnan(y[p4_idx]):
                p_val = p4_lookup.get((variant, fs))
                if p_val is not None and p_val >= 0.05:
                    ax.scatter([p4_idx], [y[p4_idx]], s=70, facecolor='white', edgecolor=color,
                               linewidths=2.2, zorder=4)
                    ax.annotate(f'n.s. (p={p_val:.2f})', xy=(p4_idx, y[p4_idx]),
                                xytext=(p4_idx + 0.12, y[p4_idx]), fontsize=14, color=color,
                                va='center', ha='left', zorder=5)
                # else: significant (or unknown, p4_lookup empty) -- leave the
                # plain filled marker from the line above as-is.

                if p4_key is not None:
                    k_n = linearity_lookup.get((p4_key, fs, variant))
                    if k_n is not None:
                        k, n_lin = k_n
                        ax.annotate(f'{k}/{n_lin}', xy=(p4_idx, y[p4_idx]),
                                    textcoords='offset points', xytext=(-linearity_label_gap, 0),
                                    fontsize=12, color=color, fontweight='bold',
                                    va='center', ha='right', zorder=5)

        ax.set_xticks(x)
        ax.set_xticklabels([format_paradigm_name(p) for p in paradigm_order], rotation=25, ha='right',
                            fontsize=14)
        ax.tick_params(axis='y', labelsize=14)
        ax.axhline(0, color='gray', lw=0.8, ls='--')
        # ax.set_title(format_feature_set_name(fs))
        # ax.set_xlabel("paradigm (easy → hard)")
    axes[0].set_ylabel("Mean r", fontsize=14)

    # One legend for the whole figure, in the bottom-right whitespace of the
    # last panel, instead of direct-labeling each line at the right edge --
    # every line trends downward across the paradigm difficulty gradient
    # (easy -> hard), so that corner is reliably empty. Order follows
    # `model_variants` (not sorted by y) and is restricted to variants that
    # actually got plotted somewhere (`plotted_variants`), so a caller
    # passing a variant with no data anywhere doesn't get an orphaned
    # legend entry.
    handles = [
        Line2D([0], [0], color=MODEL_VARIANT_COLORS.get(variant, 'gray'), marker='o',
               linewidth=2, markersize=8, label=format_model_name(variant))
        for variant in model_variants if variant in plotted_variants
    ]
    if handles:
        axes[-1].legend(handles=handles, loc='lower right', fontsize=14, framealpha=0.9)

    plt.tight_layout()
    return fig


def build_main_results_table(subj_r, di_liberto_df, model_variants=MODEL_VARIANTS, feature_sets=FEATURE_SETS):
    """Paper Table 1a / 1b (§4.1): one row per model_variant, columns = the
    Di Liberto-replication mean r (per-subject LOOCV, from
    `analyze_results.combine_model_results`'s output over results/baselines
    -- pass as `di_liberto_df`, with columns including 'model', 'feature_set',
    'subject', 'r'), the null-baseline mean r, one mean-r column per paradigm
    in PARADIGM_ORDER, Paradigm 4 at the null-matched n, and the permutation
    p-value for Paradigm 4 (matched) vs. null.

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
            p2_s = subj_series(subj_r, 'paradigm2_within_subject_across_stimulus', variant, fs)
            p3_s = subj_series(subj_r, 'paradigm3_across_subject_within_stimulus', variant, fs)
            p4_s = subj_series(subj_r, 'paradigm4_across_subject_across_stimulus', variant, fs)

            row[f'{format_paradigm_name("null_baseline")} (mean r)'] = null_s.mean() if len(null_s) else np.nan
            row[format_paradigm_name('paradigm2_within_subject_across_stimulus')] = p2_s.mean() if len(p2_s) else np.nan
            row[format_paradigm_name('paradigm3_across_subject_within_stimulus')] = p3_s.mean() if len(p3_s) else np.nan
            row[f'{format_paradigm_name("paradigm4_across_subject_across_stimulus")} (full, n=20)'] = \
                p4_s.mean() if len(p4_s) else np.nan

            matched_r, matched_n_row, p_val = paradigm4_vs_null_matched(subj_r, variant, fs)
            row['_matched_r'] = matched_r
            row['_matched_n'] = matched_n_row
            row[f'p ({format_paradigm_name("paradigm4_across_subject_across_stimulus")} vs. null, matched n)'] = p_val

            rows.append(row)

        # Matched n is fixed by the null-baseline subject set, so it's the same
        # for every variant that has any null-baseline data at all -- take the
        # max over variants (0 for a variant with no null-baseline pkls yet,
        # e.g. boosting) so the column name mirrors the "full, n=20" column
        # above instead of embedding a per-row n (which produced a separate,
        # always-empty column for any variant with zero overlap).
        matched_n = max((row['_matched_n'] for row in rows), default=0)
        for row in rows:
            row[f'{format_paradigm_name("paradigm4_across_subject_across_stimulus")} (matched, n={matched_n})'] = \
                row.pop('_matched_r')
            del row['_matched_n']
        tables[fs] = pd.DataFrame(rows).round(4)
    return tables


# Short column headers for the paper's generalization table -- the formal
# PARADIGM_DISPLAY_NAMES ('Hold-out Songs & Subjects') don't fit a two-column
# table, and the caption already refers to the conditions by these short
# names. LaTeX-escaped as written (the '&' must stay '\&'). Edit here rather
# than at the call site so every regeneration of the table matches the paper.
LATEX_PARADIGM_HEADERS = {
    'null_baseline': 'Null',
    'paradigm2_within_subject_across_stimulus': 'Song',
    'paradigm3_across_subject_within_stimulus': 'Subj.',
    'paradigm4_across_subject_across_stimulus': r'Song \& Subj.',
}

_DEFAULT_LATEX_CAPTION = (
    r'Generalization performance by condition (mean $r$). $^\dagger$ Dagger indicates '
    r'significant improvement over all three linear baselines after paired permutation '
    r'testing and FDR correction. Asterisks indicate significance vs.\ the Null baseline '
    r'($^{*}p<.05$, $^{**}p<.01$, $^{***}p<.001$) when Song \& Subj.\ uses the '
    r'subject-matched $n$={matched_n} subsample.'
)


def _latex_stars(p):
    """LaTeX superscript significance marker for a p-value ('' if ns/NaN)."""
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return ''
    if p < 0.001:
        return r'$^{***}$'
    if p < 0.01:
        return r'$^{**}$'
    if p < 0.05:
        return r'$^{*}$'
    return ''


def _beats_all_linear(linearity_pvalues, variant, feature_set, paradigms, alpha=0.05):
    """True if `variant` significantly beat EVERY linear model it was tested
    against, at every paradigm in `paradigms` -- the dagger criterion.
    Requires p_fdr < alpha AND a positive mean_diff (mean_diff is
    nonlinear-minus-linear, see compute_linearity_pvalues_by_paradigm), so a
    significant difference in the WRONG direction never earns a dagger.
    Returns False when the model was never tested (e.g. a linear model, which
    never appears in the 'nonlinear_variant' column).
    """
    rows = linearity_pvalues[(linearity_pvalues['nonlinear_variant'] == variant)
                             & (linearity_pvalues['feature_set'] == feature_set)
                             & (linearity_pvalues['paradigm'].isin(paradigms))]
    if rows.empty:
        return False
    # Every (paradigm, linear model) cell that exists must pass, AND every
    # paradigm asked for must actually be present -- a paradigm missing from
    # linearity_pvalues would otherwise pass vacuously.
    if set(rows['paradigm'].astype(str)) != {str(p) for p in paradigms}:
        return False
    return bool(((rows['p_fdr'] < alpha) & (rows['mean_diff'] > 0)).all())


def format_generalization_latex_table(subj_r, linearity_pvalues, feature_set='acoustic',
                                       model_variants=MODEL_VARIANTS, paradigm_order=PARADIGM_ORDER,
                                       p4_display='matched', dagger_paradigms=None, alpha=0.05,
                                       column_headers=None, caption=None,
                                       label='tab:generalization', body_only=False):
    """The paper's generalization table (§4.2) as copy-pasteable LaTeX.

    One row per model, non-linear models first then linear (each group in
    `model_variants` order), columns = Null baseline mean r followed by one
    mean-r column per generalization paradigm ordered easy -> hard. Values
    are subject-level means from `subj_r` (built from combined_holdout_df via
    `build_subj_r`, so channels and folds are already collapsed to one r per
    subject -- the unit of replication, see §3.5).

    Two annotations, matching the caption:
      dagger on the model name -- that non-linear model significantly beat
        EVERY linear baseline (p_fdr < alpha and a positive mean_diff) at
        every paradigm in `dagger_paradigms` (default: all paradigms in the
        table). Read from `linearity_pvalues`, i.e.
        compute_linearity_pvalues_by_paradigm's output -- pass it built with
        the SAME feature_set as this table, since its FDR correction is
        applied jointly across whatever family it was given.
      asterisks on the last column -- paradigm 4 vs. the null baseline, from
        `paradigm4_vs_null_matched` (the subject-matched subsample, since
        the null baseline runs on paradigm 3's smaller held-out subject set).

    `p4_display` picks what the paradigm-4 column SHOWS: 'matched' (default,
    the mean over just the null-matched subsample, which is what the caption
    describes and what the p-value is computed on) or 'full' (the mean over
    all of paradigm 4's test subjects). The p-value is from the matched
    subsample either way; 'full' therefore pairs a displayed mean with a
    p-value computed on a subset of it, so prefer 'matched' unless the text
    explicitly distinguishes the two.

    The best value in each generalization column is wrapped in \\textbf{};
    the Null column is not bolded (a higher null is not a better result).

    Returns the LaTeX string (also printed-ready); `body_only=True` returns
    just the tabular rows without the surrounding table/tabular environment.
    """
    # PARADIGM_ORDER runs null, then hardest -> easiest (it drives the
    # generalization line plot's x-axis); the table reads easy -> hard, so
    # the non-null paradigms are reversed here.
    gen_paradigms = [p for p in paradigm_order if p != 'null_baseline'][::-1]
    if dagger_paradigms is None:
        dagger_paradigms = gen_paradigms
    headers = {**LATEX_PARADIGM_HEADERS, **(column_headers or {})}

    nonlinear = [v for v in model_variants if not is_linear_model(v)]
    linear = [v for v in model_variants if is_linear_model(v)]
    ordered_variants = nonlinear + linear

    p4_key = 'paradigm4_across_subject_across_stimulus'
    rows = []
    matched_n = 0
    for variant in ordered_variants:
        name = format_model_name(variant)
        if _beats_all_linear(linearity_pvalues, variant, feature_set, dagger_paradigms, alpha):
            name += r'$^\dagger$'

        null_s = subj_series(subj_r, 'null_baseline', variant, feature_set)
        values = [null_s.mean() if len(null_s) else np.nan]
        for paradigm in gen_paradigms:
            s = subj_series(subj_r, paradigm, variant, feature_set)
            values.append(s.mean() if len(s) else np.nan)

        matched_r, n_matched, p_val = paradigm4_vs_null_matched(subj_r, variant, feature_set)
        matched_n = max(matched_n, n_matched)
        if p4_display == 'matched':
            values[1 + gen_paradigms.index(p4_key)] = matched_r
        elif p4_display != 'full':
            raise ValueError(f"p4_display must be 'full' or 'matched', got {p4_display!r}")

        # permutation_test returns count/n_permutations with no add-one
        # correction, so an observed difference more extreme than all 10,000
        # permutations comes back as exactly 0.0. A permutation p-value of 0
        # is not a valid quantity to print, and at the matched n it would
        # also claim a precision the test cannot reach (the exact two-tailed
        # floor is 2/2**n), so flag it rather than emit '***' silently.
        if p_val == 0:
            warnings.warn(
                f"{variant}: paradigm-4-vs-null p-value is exactly 0 (n={n_matched}). "
                f"Report it as p < 1/n_permutations, not p = 0; the exact two-tailed "
                f"floor at this n is {2 / 2 ** n_matched:.4g}.")
        rows.append({'name': name, 'values': values, 'stars': _latex_stars(p_val)})

    # Bold the best value in each generalization column (not the Null column).
    best_idx = {}
    for col in range(1, 1 + len(gen_paradigms)):
        col_vals = [r['values'][col] for r in rows]
        if np.all(np.isnan(col_vals)):
            continue
        best_idx[col] = int(np.nanargmax(col_vals))

    def cell(value, col, row_idx, is_last):
        if np.isnan(value):
            return '---'
        text = f'{value:.4f}'
        if best_idx.get(col) == row_idx:
            text = rf'\textbf{{{text}}}'
        return text + (rows[row_idx]['stars'] if is_last else '')

    name_w = max(len(r['name']) for r in rows)
    body_lines = []
    for i, row in enumerate(rows):
        cells = [cell(v, c, i, is_last=(c == len(gen_paradigms)))
                 for c, v in enumerate(row['values'])]
        widths = [8] * len(cells)
        padded = [c.ljust(w) for c, w in zip(cells, widths)]
        body_lines.append(f"{row['name'].ljust(name_w)} & " + ' & '.join(padded) + r' \\')
    body = '\n'.join(body_lines)
    if body_only:
        return body

    header_cells = [headers.get(p, format_paradigm_name(p)) for p in ['null_baseline'] + gen_paradigms]
    caption_text = (caption or _DEFAULT_LATEX_CAPTION).replace('{matched_n}', str(matched_n))

    return '\n'.join([
        r'\begin{table}[t]',
        r'\centering',
        r'\begin{tabular}{l' + 'r' * len(header_cells) + '}',
        r'\toprule',
        'Model'.ljust(name_w) + ' & ' + ' & '.join(h.ljust(8) for h in header_cells) + r' \\',
        r'\midrule',
        body,
        r'\bottomrule',
        r'\end{tabular}',
        rf'\caption{{{caption_text}}}',
        rf'\label{{{label}}}',
        r'\end{table}',
    ])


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
                rows.append({'paradigm': format_paradigm_name(paradigm), 'model_variant': variant,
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
                rows.append({'paradigm': format_paradigm_name(paradigm), 'model_variant': variant,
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
    null_baseline, paradigm3, paradigm4; paradigm 2 includes every subject
    in every fold so a musician/non-musician split there isn't the balanced
    comparison the paper's design guarantees).

    Returns (descriptive_df, ttest_df).
    """
    descriptive_df = (
        subj_r.groupby(['paradigm', 'model_variant', 'feature_set', 'subject_type'], observed=True)['r']
        .agg(['mean', 'std', 'count'])
        .round(4)
        .reset_index()
    )
    descriptive_df['paradigm'] = descriptive_df['paradigm'].map(format_paradigm_name)
    descriptive_df = descriptive_df.set_index(['paradigm', 'model_variant', 'feature_set', 'subject_type'])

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
                    'paradigm': format_paradigm_name(paradigm), 'model_variant': variant,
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
