"""
analyze_results.py — plotting and aggregation helpers for comparing TRF model
results loaded from the pickles written by results.py (see run_models.ipynb,
part 3 "Examining Results").

Moved out of run_models.ipynb to keep the notebook focused on execution; the
notebook imports these and calls them directly, unchanged from their original
notebook definitions.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
from scipy.signal import find_peaks
from statsmodels.stats.multitest import fdrcorrection
from IPython.display import display

import eelbrain
import mne
import soundfile as sf

import results as res
import utils
from model_names import format_model_name, FEATURE_SET_LABELS, is_linear_model
from generalization_holdout.analyze_holdout_results import MODEL_VARIANT_COLORS

# Use Arial where installed; fall back to metric-compatible substitutes
# (Helvetica/Liberation Sans/Arimo) so plots stay visually close to Arial
# on systems where it isn't available (e.g. Linux without MS core fonts).
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = [
    'Arial', 'Helvetica', 'Liberation Sans', 'Arimo', 'DejaVu Sans',
]

# ── Geometry for figures that go into ONE column of a two-column paper ─────
#
# Those figures are drawn at roughly 2x a paper column (~3.4in) and scaled
# down on the page: at PAPER_COLUMN_WIDTH inches wide, PAPER_COLUMN_FONT_SIZE
# pt type lands at ~7.7pt in print, and saving at PAPER_COLUMN_DPI keeps it
# sharp through that reduction. The type is deliberately large *relative to
# the axes* -- widening a figure without raising its font sizes to match is
# exactly what makes this kind of plot unreadable at column width, so change
# the two together.
PAPER_COLUMN_WIDTH = 6.2
PAPER_COLUMN_FONT_SIZE = 14
PAPER_COLUMN_SMALL_FONT_SIZE = 12   # legends and margin annotations only
PAPER_COLUMN_DPI = 300

# Candidate montages to resolve scalp positions from channel *names* alone
# (the pickle schema doesn't save real electrode positions) -- mirrors
# results.py's _CANDIDATE_MONTAGES / _build_sensor fallback list, kept
# separate here since this is an mne Info, not an eelbrain Sensor.
_TOPOMAP_CANDIDATE_MONTAGES = ('biosemi64', 'standard_1020', 'standard_1005')


def permutation_test(a, b, n_permutations=10000, two_tailed=True, seed=42):
    """Sign-flip permutation test for paired data.

    NaN-safe: pairs where either a or b is NaN (e.g. a zero-variance
    channel's undefined Pearson r) are dropped before testing. Without this,
    a single NaN makes `observed`/every `perm_mean` NaN, and NaN comparisons
    are always False -- so the rejection count silently stays 0 and p_val
    comes out as a spurious 0.0 (looks maximally significant) instead of
    flagging that the test was undefined. Returns (nan, nan) if fewer than 2
    valid pairs remain.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    valid = ~(np.isnan(a) | np.isnan(b))
    a, b = a[valid], b[valid]
    if len(a) < 2:
        return np.nan, np.nan

    rng = np.random.default_rng(seed)
    diff = b - a
    observed = diff.mean()

    count = 0
    for _ in range(n_permutations):
        signs = rng.choice([-1, 1], size=len(diff))
        perm_mean = (signs * diff).mean()
        if two_tailed:
            count += abs(perm_mean) >= abs(observed)
        else:
            count += perm_mean >= observed

    p_val = count / n_permutations
    return observed, p_val


def compute_linearity_pvalues(model_subject_r, nonlinear_tags, linear_tags, n_permutations=10000):
    """Paired permutation-test p-value matrix (acoustic-only r) for every
    non-linear model vs. every linear model -- i.e. does adding
    non-linearity change performance, as opposed to `permutation_test`'s
    other use here (acoustic vs. full, same model).

    `model_subject_r` is {model_tag: {subject: r}}; each cell pairs on
    subjects present for both of that cell's two models. FDR correction
    (Benjamini-Hochberg) is applied jointly across every cell so the full
    len(nonlinear_tags) x len(linear_tags) family controls its false
    discovery rate as one unit, not per-row/per-column.

    Returns a DataFrame indexed by non-linear model_tag with a 2-level
    column MultiIndex (linear model_tag, ['p_fdr', 'mean_diff']) --
    mean_diff is nonlinear-mean minus linear-mean, so positive means the
    non-linear model scored higher. Returns None if no cell had >=2 paired
    subjects (e.g. no subject overlap anywhere).
    """
    raw_p = {}
    mean_diff = {}
    for nl in nonlinear_tags:
        for lin in linear_tags:
            subs = sorted(set(model_subject_r[nl]) & set(model_subject_r[lin]))
            if len(subs) < 2:
                continue
            a = np.array([model_subject_r[lin][s] for s in subs])
            b = np.array([model_subject_r[nl][s] for s in subs])
            d, p = permutation_test(a, b, n_permutations=n_permutations)
            raw_p[(nl, lin)] = p
            mean_diff[(nl, lin)] = d

    if not raw_p:
        return None

    keys = list(raw_p.keys())
    _, p_fdr = fdrcorrection(np.array([raw_p[k] for k in keys]))

    result = pd.DataFrame(index=nonlinear_tags,
                           columns=pd.MultiIndex.from_product([linear_tags, ['p_fdr', 'mean_diff']]))
    for (nl, lin), p_corrected in zip(keys, p_fdr):
        result.loc[nl, (lin, 'p_fdr')] = p_corrected
        result.loc[nl, (lin, 'mean_diff')] = mean_diff[(nl, lin)]
    return result


def format_linearity_pvalue_table(linearity_pvals):
    """`compute_linearity_pvalues`'s raw MultiIndex frame (keyed by
    model_tag), reshaped into a display-ready non-linear x linear grid of
    'p=... sig (Δr=...)' strings with formal model names substituted for
    model_tags -- for `display()` only, matching format_model_table's
    display-vs-analysis split."""
    linear_tags = list(linearity_pvals.columns.get_level_values(0).unique())
    out = pd.DataFrame(index=[format_model_name(t) for t in linearity_pvals.index],
                        columns=[format_model_name(t) for t in linear_tags])
    for nl in linearity_pvals.index:
        for lin in linear_tags:
            p = linearity_pvals.loc[nl, (lin, 'p_fdr')]
            d = linearity_pvals.loc[nl, (lin, 'mean_diff')]
            sig = _sig_label(p)
            out.loc[format_model_name(nl), format_model_name(lin)] = f'p={p:.3f} {sig} (Δr={d:+.4f})'
    out.index.name = 'Non-linear model'
    out.columns.name = 'vs. Linear model'
    return out


def _sig_label(p_val):
    return '***' if p_val < 0.001 else '**' if p_val < 0.01 else '*' if p_val < 0.05 else ''


def plot_model_comparison(models=None, n_subjects=20, pickle_folder='baselines'):
    """
    Create a single figure showing side-by-side violins of mean CV correlation
    (acoustic vs full) for multiple models, followed by a grouped bar chart of
    each subject's mean full-model r, one colored bar per model. Prints a
    p-value / mean-diff table below the plots.

    Per-subject r is built from r_per_channel (mean over channels -> one
    scalar per subject), the whole-session-concatenated Pearson r that
    TRF_*.py/results.build_result reports and that
    combine_model_results_r_per_channel/build_main_results_table's Di
    Liberto-replication column also use -- so this figure's numbers are on
    the same basis as Table 1a/1b, not combine_model_results'/
    plot_channel_performance's per_trial_r-averaged statistic (see those
    functions' docstrings for why they still use per_trial_r).

    Axis label is plain "Mean r" (not "Mean CV Correlation") to match
    generalization_holdout.analyze_holdout_results.
    plot_ordered_generalization_line_plot's y-axis -- both are now the same
    statistic (per-channel r on concatenated held-out predictions, averaged
    over channels/subjects), so the numbers ARE comparable across the two
    figures. What differs is the held-out split each r is computed over:
    this figure evaluates leave-one-trial-out cross-validation within a
    subject's own recording session, while the holdout figure evaluates
    generalization to entirely held-out subjects/stimuli (paradigms 1-4).
    That distinction belongs in the caption/text, not the axis label.
    """
    if models is None:
        models = ['boosting', 'sklearn_ridge', 'mne_ridge', 'conv_linear', 'conv_nonlinear', 'conv_simple', 'transformer_attn', 'transformer_simple' ]

    colors = ['steelblue', 'darkorange']
    fig, ax = plt.subplots(figsize=(12, 6))

    spacing = 3
    centers = []
    legend_handles = [
        Patch(facecolor=colors[0], edgecolor='none', label=FEATURE_SET_LABELS['acoustic']),
        Patch(facecolor=colors[1], edgecolor='none', label=FEATURE_SET_LABELS['acoustic_and_surprisal'])
    ]

    stats_rows = []
    model_subject_r_full = {}  # model_name -> {sub: mean r across channels, full condition}
    model_subject_r_acoustic = {}  # model_name -> {sub: mean r across channels, acoustic condition}
    plotted_models = []  # models that actually had >=1 subject's data on disk
    skipped_models = []  # models with zero matching pkl files (e.g. not yet rerun)

    for model_name in models:
        r_acoustic_per_sub = []
        r_full_per_sub = []
        subs_used = []

        for sub in range(1, n_subjects + 1):
            try:
                a = eelbrain.load.unpickle(f"results/{pickle_folder}/Sub{sub}__{model_name}__acoustic.pkl")
                f = eelbrain.load.unpickle(f"results/{pickle_folder}/Sub{sub}__{model_name}__acoustic_and_surprisal.pkl")
            except FileNotFoundError:
                # skip missing subjects for this model
                continue

            # whole-session-concatenated r, mean over channels -> one scalar
            # per subject. nanmean guards the rare zero-variance channel
            # where pearsonr returns NaN. Every valid pickle has
            # r_per_channel (build_result guarantees it, including for
            # eelbrain.boosting), so unlike the old per_trial_r-based version
            # of this loop, no model/subject needs to be skipped here.
            a_r, f_r = np.asarray(a['r_per_channel']), np.asarray(f['r_per_channel'])
            r_acoustic_per_sub.append(np.nanmean(a_r))
            r_full_per_sub.append(np.nanmean(f_r))
            subs_used.append(sub)

        if len(r_acoustic_per_sub) == 0:
            skipped_models.append(model_name)
            continue

        r_acoustic_per_sub = np.array(r_acoustic_per_sub)
        r_full_per_sub = np.array(r_full_per_sub)
        model_subject_r_full[model_name] = dict(zip(subs_used, r_full_per_sub))
        model_subject_r_acoustic[model_name] = dict(zip(subs_used, r_acoustic_per_sub))

        i = len(plotted_models)
        plotted_models.append(model_name)
        base = i * spacing
        pos = [base + 1, base + 2]
        centers.append((pos[0] + pos[1]) / 2)

        parts = ax.violinplot([r_acoustic_per_sub, r_full_per_sub],
                              positions=pos, showmedians=False, showextrema=False)
        for pc, color in zip(parts['bodies'], colors):
            pc.set_facecolor(color)
            pc.set_alpha(0.6)

        # connect paired subject points within this model
        for j in range(len(r_acoustic_per_sub)):
            ax.plot([pos[0], pos[1]],
                    [r_acoustic_per_sub[j], r_full_per_sub[j]],
                    color='gray', alpha=0.4, linewidth=0.7)

        # scatter with jitter
        jitter = np.random.uniform(-0.04, 0.04, size=len(r_acoustic_per_sub))
        ax.scatter(np.full(len(r_acoustic_per_sub), pos[0]) + jitter, r_acoustic_per_sub,
                   color=colors[0], edgecolors='white', linewidths=0.5, s=40, alpha=0.8, zorder=4)
        jitter = np.random.uniform(-0.04, 0.04, size=len(r_full_per_sub))
        ax.scatter(np.full(len(r_full_per_sub), pos[1]) + jitter, r_full_per_sub,
                   color=colors[1], edgecolors='white', linewidths=0.5, s=40, alpha=0.8, zorder=4)

        # mean ± SEM markers
        acoustic_mean = r_acoustic_per_sub.mean()
        full_mean = r_full_per_sub.mean()
        for k, d in enumerate([r_acoustic_per_sub, r_full_per_sub], start=0):
            mean_val = d.mean()
            sem = d.std() / np.sqrt(len(d))
            ax.errorbar(pos[k], mean_val, yerr=sem, fmt='o', color='black',
                        markersize=6, capsize=4, linewidth=1.5, zorder=5)
            # ax.text(pos[k] + 0.08, mean_val, f'Mean: {mean_val:.4f}',
            #                 color='black', fontsize=10, fontweight='bold', zorder=6) #va='center', ha='left',

        # optional: compute and display p-value for this model
        try:
            mean_diff, p_val = permutation_test(r_acoustic_per_sub, r_full_per_sub,
                                                n_permutations=10000, two_tailed=True)
            sig_label = _sig_label(p_val)
            y_bracket = max(r_acoustic_per_sub.max(), r_full_per_sub.max()) + 0.005
            stats_rows.append({'model': format_model_name(model_name), 'model_tag': model_name,
                                'acoustic_mean_r': acoustic_mean, 'full_mean_r': full_mean,
                                'p_val': p_val, 'mean_diff': mean_diff})
            ax.plot([pos[0], pos[0], pos[1], pos[1]],
                    [y_bracket - 0.003, y_bracket, y_bracket, y_bracket - 0.003],
                    color='black', linewidth=1.0)
            ax.text((pos[0] + pos[1]) / 2, y_bracket + 0.003, f'p={p_val:.3f} {sig_label}',
                    ha='center', va='bottom', fontsize=9, fontweight='bold')
        except Exception:
            pass

    if skipped_models:
        print(f"[warn] no pickles found under results/{pickle_folder}/ for: {skipped_models} "
              f"-- excluded from the plot below")

    ax.set_xticks(centers)
    ax.set_xticklabels([format_model_name(m) for m in plotted_models], fontsize=9)
    ax.set_xlim(-0.5, spacing * len(plotted_models) - 0.5)
    ax.set_ylim(-0.01, 0.15)
    ax.set_ylabel('Mean r', fontsize=12)
    ax.set_title(f'Comparison Across Models', fontsize=13)
    ax.axhline(0, color='gray', linewidth=0.8, linestyle='--', alpha=0.5)

    ax.legend(handles=legend_handles, loc='upper left')
    plt.tight_layout()
    plt.show()

    stats_df = pd.DataFrame(stats_rows)
    display(stats_df)

    # ── Figure 2 – per-subject mean r (full model), grouped bar per model ────────
    # Fixed-order, colorblind-validated categorical palette (one hue per model).
    model_palette = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100',
                      '#e87ba4', '#008300', '#4a3aa7', '#e34948']

    plotted_models = list(model_subject_r_full.keys())
    all_subs = sorted(set().union(*[set(d) for d in model_subject_r_full.values()])) \
        if plotted_models else []

    if all_subs:
        n_models = len(plotted_models)
        bar_width = 0.8 / n_models
        x = np.arange(len(all_subs))

        fig2, ax2 = plt.subplots(figsize=(max(12, 0.55 * len(all_subs)), 6))
        for m_idx, model_name in enumerate(plotted_models):
            sub_r = model_subject_r_full[model_name]
            heights = [sub_r.get(sub, np.nan) for sub in all_subs]
            offset = (m_idx - (n_models - 1) / 2) * bar_width
            ax2.bar(x + offset, heights, width=bar_width,
                    color=model_palette[m_idx % len(model_palette)],
                    label=format_model_name(model_name), edgecolor='white', linewidth=0.5)

        ax2.set_xticks(x)
        ax2.set_xticklabels([f'Sub{sub:02d}' for sub in all_subs], rotation=45, ha='right', fontsize=9)
        ax2.set_ylabel('Mean r', fontsize=12)
        ax2.set_title('Per-Subject Correlation by Model', fontsize=13)
        ax2.axhline(0, color='gray', linewidth=0.8, linestyle='--', alpha=0.5)
        ax2.legend(loc='upper right', fontsize=9)
        plt.tight_layout()
        plt.show()

    # ── Figure 3 – Dumbbell plot: acoustic -> full mean r, split into
    # non-linear vs. linear model families (MODEL_CATEGORY / is_linear_model
    # in model_names.py) with a horizontal divider marking the boundary, and
    # ranked within each family by acoustic-only performance (highest at
    # top) -- this is the paper's non-linearity comparison, so ordering and
    # grouping both key off the acoustic feature set rather than the full
    # one. X-axis is deliberately zoomed to [0.04, 0.060] (rather than
    # starting at 0) so the acoustic->full shift, which is tiny relative to
    # the full 0-0.15 range used above, is actually legible.
    #
    # Two significance layers, answering two different questions:
    #  - the on-dumbbell asterisk (same as before): acoustic vs. full for
    #    THAT model (does surprisal help this model?), from the same
    #    permutation_test used for the Figure 1 brackets.
    #  - the right-margin "vs linear k/3" annotation on each non-linear
    #    model: how many of the 3 linear models it beats significantly on
    #    acoustic-only r (does non-linearity itself help?), from
    #    compute_linearity_pvalues -- a paired permutation test per
    #    non-linear/linear pair, FDR-corrected across all 4x3=12 pairs at
    #    once. Full per-pair p-values/effect sizes are in the table printed
    #    below the figure, not just this pass/fail summary.
    if len(stats_df):
        stats_df = stats_df.assign(is_linear=stats_df['model_tag'].map(is_linear_model))
        linear_df = stats_df[stats_df['is_linear']].sort_values('acoustic_mean_r', ascending=False)
        nonlinear_df = stats_df[~stats_df['is_linear']].sort_values('acoustic_mean_r', ascending=False)
        dumbbell_df = pd.concat([nonlinear_df, linear_df]).reset_index(drop=True)

        n = len(dumbbell_df)
        n_nonlinear = len(nonlinear_df)
        gap = 0.5  # EXTRA vertical space (on top of the normal 1-unit row
                   # spacing) separating the two family blocks
        # dumbbell_df is already ordered top-to-bottom (non-linear block,
        # best->worst, then linear block, best->worst); walk that order
        # accumulating a top-down offset with one enlarged step at the
        # block boundary, then flip so rank 0 gets the largest y (top).
        row_offset = np.zeros(n)
        for rank in range(1, n):
            row_offset[rank] = row_offset[rank - 1] + (1.0 + gap if rank == n_nonlinear else 1.0)
        y = row_offset.max() - row_offset
        divider_y = (y[n_nonlinear - 1] + y[n_nonlinear]) / 2 if 0 < n_nonlinear < n else None

        linearity_pvals = compute_linearity_pvalues(
            model_subject_r_acoustic, nonlinear_df['model_tag'].tolist(), linear_df['model_tag'].tolist())
        beats_count = {}
        if linearity_pvals is not None:
            for nl_tag in nonlinear_df['model_tag']:
                row = linearity_pvals.loc[nl_tag]
                beats_count[nl_tag] = sum(
                    (row[(lin_tag, 'p_fdr')] < 0.05) and (row[(lin_tag, 'mean_diff')] > 0)
                    for lin_tag in linear_df['model_tag'])

        fig3, ax3 = plt.subplots(figsize=(9, max(4, 0.6 * (n + gap) + 1)))

        # faint background bands so the two families read as distinct
        # groups even before the divider/labels register
        if divider_y is not None:
            ax3.axhspan(divider_y, y.max() + 0.6, color=colors[1], alpha=0.06, zorder=0)
            ax3.axhspan(y.min() - 0.6, divider_y, color=colors[0], alpha=0.06, zorder=0)

        n_lin = len(linear_df)
        for yi, row in zip(y, dumbbell_df.itertuples()):
            ax3.plot([row.acoustic_mean_r, row.full_mean_r], [yi, yi],
                     color='gray', linewidth=4, alpha=0.5, zorder=1, solid_capstyle='round')
            sig_label = _sig_label(row.p_val)
            x_mid = (row.acoustic_mean_r + row.full_mean_r) / 2
            ax3.text(x_mid, yi + 0.22, sig_label, ha='center', va='bottom',
                     fontsize=14, fontweight='bold')

            if row.model_tag in beats_count:
                k = beats_count[row.model_tag]
                ax3.text(1.02, yi, f'{k}/{n_lin}' + (' *' if k == n_lin else ''),
                         transform=ax3.get_yaxis_transform(), ha='left', va='center',
                         fontsize=12, color='dimgray', clip_on=False)

        ax3.scatter(dumbbell_df['acoustic_mean_r'], y, color=colors[0], s=80,
                    edgecolors='white', linewidths=0.7, zorder=3, label='Acoustic (envelope + onsets)')
        ax3.scatter(dumbbell_df['full_mean_r'], y, color=colors[1], s=80,
                    edgecolors='white', linewidths=0.7, zorder=3, label='Full (+ surprisal + entropy)')

        legend_handles = [
            Patch(facecolor=colors[0], edgecolor='none', label='A'),
            Patch(facecolor=colors[1], edgecolor='none', label='A+S'),
        ]
        if divider_y is not None:
            ax3.axhline(divider_y, color='black', linewidth=1.2, alpha=0.7, zorder=2)
            # legend_handles += [
            #     Patch(facecolor=colors[1], edgecolor='none', alpha=0.15, label='Non-linear models'),
            #     Patch(facecolor=colors[0], edgecolor='none', alpha=0.15, label='Linear models'),
            # ]

        ax3.set_yticks(y)
        ax3.set_yticklabels(dumbbell_df['model'], fontsize=14, rotation=45, ha='right',
                             rotation_mode='anchor')
        ax3.set_ylim(y.min() - 0.7, y.max() + 0.6)
        ax3.set_xlim(0.04, 0.060)
        ax3.xaxis.set_major_formatter(FormatStrFormatter('%.3f'))
        ax3.set_xlabel('Mean r', fontsize=14)
        # ax3.set_title('Acoustic → Full Model Comparison, Split by Linearity', fontsize=13)
        ax3.grid(axis='x', linestyle='--', alpha=0.3, zorder=0)
        ax3.legend(handles=legend_handles, loc='lower right', fontsize=14)
        plt.tight_layout()
        fig3.subplots_adjust(right=0.78)  # room for the "vs linear k/3" margin annotations
        plt.show()

        if linearity_pvals is not None:
            print("\nNon-linear vs. linear significance (acoustic feature set only; paired "
                  "permutation test per pair, FDR-corrected across all "
                  f"{len(nonlinear_df)}x{len(linear_df)} comparisons):")
            display(format_linearity_pvalue_table(linearity_pvals))

    return stats_df


def plot_model_comparison_acoustic(models=None, n_subjects=20, pickle_folder='baselines'):
    """
    Acoustic-only counterpart to the Figure 3 dumbbell block inside
    plot_model_comparison: same row layout (non-linear models stacked above
    linear models, ranked best->worst by acoustic_mean_r within each family,
    with a divider + background shading marking the boundary) and the same
    right-margin "beats k/n_linear" significance annotation from
    compute_linearity_pvalues, but with no `full`/acoustic_and_surprisal
    condition at all -- only f"results/{pickle_folder}/Sub{{sub}}__{{model}}__
    acoustic.pkl" is loaded (the acoustic_and_surprisal pickle is never
    touched here, unlike plot_model_comparison).

    Produces two figures over the same ranked row layout:
      Plot A -- Cleveland dot plot: one dot per model at acoustic_mean_r with
        a horizontal SEM whisker, x-axis zoomed tightly to the data.
      Plot B -- horizontal violin per model of the full per-subject acoustic
        r distribution (mean +/- SEM overlaid), x-axis sized to fit every
        subject's value rather than zoomed to the means.

    Both figures are drawn for ONE column of a two-column paper -- see
    PAPER_COLUMN_WIDTH for the sizing rule. Only the width is pinned there;
    the height follows the model count at a fixed per-row pitch, so adding
    models makes the figure taller rather than squeezing the rows together.

    Black-and-white printing: the only thing in these figures that carried
    meaning in colour was the pair of family bands, and it carried it in hue
    alone -- a steelblue and a darkorange tint at alpha 0.06, which greyscale
    conversion flattens into the same near-white. The non-linear band is now a
    grey wash and the linear band plain white, and both are named in small
    italics at their outer edge, so the split reads from the figure with no
    colour at all. Everything else (one dot/violin colour for every model,
    black error bars, grey margin annotations) was already colour-free.

    Returns stats_df (columns: model, model_tag, acoustic_mean_r, sem,
    is_linear), matching plot_model_comparison's return convention.
    """
    if models is None:
        models = ['boosting', 'sklearn_ridge', 'mne_ridge', 'conv_linear', 'conv_nonlinear', 'conv_simple', 'transformer_attn', 'transformer_simple' ]

    color = 'steelblue'
    # Family bands. These used to be a steelblue and a darkorange tint at
    # alpha 0.06, which is a hue difference and nothing else: printed in black
    # and white both collapse to the same near-white grey (#f7f8fa vs #fefaf5)
    # and the linear/non-linear split -- the whole point of the layout --
    # disappears. Encoded by lightness instead: the non-linear band gets a
    # real grey wash, the linear band is left white, and each is named in
    # small type at its outer edge so neither the colour nor the caption has
    # to carry it. The divider line between them stays as it was.
    band_face = '0.86'        # non-linear (top) band; linear band is white
    band_label_color = '0.35'

    stats_rows = []
    model_subject_r_acoustic = {}  # model_tag -> {sub: mean r across channels, acoustic condition}
    skipped_models = []

    for model_name in models:
        r_acoustic_per_sub = []
        subs_used = []

        for sub in range(1, n_subjects + 1):
            try:
                a = eelbrain.load.unpickle(f"results/{pickle_folder}/Sub{sub}__{model_name}__acoustic.pkl")
            except FileNotFoundError:
                continue

            a_r = np.asarray(a['r_per_channel'])
            r_acoustic_per_sub.append(np.nanmean(a_r))
            subs_used.append(sub)

        if len(r_acoustic_per_sub) == 0:
            skipped_models.append(model_name)
            continue

        r_acoustic_per_sub = np.array(r_acoustic_per_sub)
        model_subject_r_acoustic[model_name] = dict(zip(subs_used, r_acoustic_per_sub))

        mean_r = r_acoustic_per_sub.mean()
        sem = r_acoustic_per_sub.std() / np.sqrt(len(r_acoustic_per_sub))
        stats_rows.append({'model': format_model_name(model_name), 'model_tag': model_name,
                            'acoustic_mean_r': mean_r, 'sem': sem})

    if skipped_models:
        print(f"[warn] no pickles found under results/{pickle_folder}/ for: {skipped_models} "
              f"-- excluded from the plots below")

    stats_df = pd.DataFrame(stats_rows)
    if len(stats_df) == 0:
        return stats_df

    stats_df = stats_df.assign(is_linear=stats_df['model_tag'].map(is_linear_model))

    # ── shared row layout: non-linear models on top, linear on the bottom,
    # ranked best->worst by acoustic_mean_r within each family, with an
    # extra vertical gap at the group boundary -- identical math to the
    # Figure 3 dumbbell block in plot_model_comparison, just without a
    # second (full) condition to pair against.
    linear_df = stats_df[stats_df['is_linear']].sort_values('acoustic_mean_r', ascending=False)
    nonlinear_df = stats_df[~stats_df['is_linear']].sort_values('acoustic_mean_r', ascending=False)
    ranked_df = pd.concat([nonlinear_df, linear_df]).reset_index(drop=True)

    n = len(ranked_df)
    n_nonlinear = len(nonlinear_df)
    n_lin = len(linear_df)
    gap = 0.5
    row_offset = np.zeros(n)
    for rank in range(1, n):
        row_offset[rank] = row_offset[rank - 1] + (1.0 + gap if rank == n_nonlinear else 1.0)
    y = row_offset.max() - row_offset
    divider_y = (y[n_nonlinear - 1] + y[n_nonlinear]) / 2 if 0 < n_nonlinear < n else None

    linearity_pvals = compute_linearity_pvalues(
        model_subject_r_acoustic, nonlinear_df['model_tag'].tolist(), linear_df['model_tag'].tolist())
    beats_count = {}
    if linearity_pvals is not None:
        for nl_tag in nonlinear_df['model_tag']:
            row = linearity_pvals.loc[nl_tag]
            beats_count[nl_tag] = sum(
                (row[(lin_tag, 'p_fdr')] < 0.05) and (row[(lin_tag, 'mean_diff')] > 0)
                for lin_tag in linear_df['model_tag'])

    # Rows keep a real pitch at the one-column width instead of the figure
    # just getting squatter: the 45-degree y tick labels tile along the
    # diagonal, so a PAPER_COLUMN_FONT_SIZE label needs ~0.27in of pitch to
    # clear its neighbour and 0.5in leaves it legible rather than merely
    # non-overlapping. Height is free here -- it's the width that has to
    # match the column, so don't trade this away to make the figure shorter.
    row_pitch = 0.5
    fig_height = max(2.8, row_pitch * (n + gap) + 0.7)
    legend_handles = [Patch(facecolor=color, edgecolor='none', label='Acoustic (envelope + onsets)')]

    def _add_shading_and_divider(ax):
        if divider_y is None:
            return
        top, bottom = y.max() + 0.6, y.min() - 0.6
        ax.axhspan(divider_y, top, facecolor=band_face, edgecolor='none', zorder=0)
        ax.axhline(divider_y, color='black', linewidth=1.2, alpha=0.7, zorder=2)
        # Band names, tucked against the outer edge of each band: above the
        # top row's marker and below the bottom row's, so they never sit on
        # the data (the dots span +/-0 and the violins +/-violin_width/2 < 0.4
        # about each row, and these sit 0.45 out).
        for label, y_text, va in (('Non-linear', y.max() + 0.45, 'center'),
                                  ('Linear', y.min() - 0.45, 'center')):
            ax.text(0.015, y_text, label, transform=ax.get_yaxis_transform(),
                    ha='left', va=va, fontsize=PAPER_COLUMN_SMALL_FONT_SIZE,
                    color=band_label_color, style='italic', zorder=4)

    def _add_beats_annotation(ax):
        for yi, row in zip(y, ranked_df.itertuples()):
            if row.model_tag in beats_count:
                k = beats_count[row.model_tag]
                ax.text(1.02, yi, f'{k}/{n_lin}',
                        transform=ax.get_yaxis_transform(), ha='left', va='center',
                        fontsize=PAPER_COLUMN_SMALL_FONT_SIZE, color='dimgray', clip_on=False)

    def _finish_axes(ax, xlabel='Mean r'):
        ax.set_yticks(y)
        ax.set_yticklabels(ranked_df['model'], fontsize=PAPER_COLUMN_FONT_SIZE, rotation=45,
                            ha='right', rotation_mode='anchor')
        ax.set_ylim(y.min() - 0.7, y.max() + 0.6)
        ax.xaxis.set_major_formatter(FormatStrFormatter('%.3f'))
        # 5-decimal-wide tick labels at 14pt collide at this width on
        # matplotlib's default tick density; 4 bins is what fits.
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.tick_params(axis='x', labelsize=PAPER_COLUMN_FONT_SIZE)
        ax.set_xlabel(xlabel, fontsize=PAPER_COLUMN_FONT_SIZE)
        # alpha 0.3 on a light band is all but invisible in a greyscale
        # print; a solid grey at 0.5 still reads as a background rule.
        ax.grid(axis='x', linestyle='--', color='0.55', alpha=0.5, linewidth=0.7, zorder=1)
        # ax.legend(handles=legend_handles, loc='lower right', fontsize=12)

    # ── Plot A -- Cleveland dot plot with SEM whiskers ────────────────────
    figA, axA = plt.subplots(figsize=(PAPER_COLUMN_WIDTH, fig_height))
    _add_shading_and_divider(axA)

    axA.errorbar(ranked_df['acoustic_mean_r'], y, xerr=ranked_df['sem'], fmt='none',
                 ecolor='black', elinewidth=1.3, capsize=4, zorder=2)
    axA.scatter(ranked_df['acoustic_mean_r'], y, color=color, s=80,
                edgecolors='white', linewidths=0.7, zorder=3)
    _add_beats_annotation(axA)

    lo = (ranked_df['acoustic_mean_r'] - ranked_df['sem']).min()
    hi = (ranked_df['acoustic_mean_r'] + ranked_df['sem']).max()
    margin = 0.1 * (hi - lo) if hi > lo else 0.005
    axA.set_xlim(lo - margin, hi + margin)
    # axA.set_title('Acoustic-Only Model Comparison', fontsize=13)
    _finish_axes(axA)

    plt.tight_layout()
    # Room for the "vs linear k/n" margin annotations. 0.88 rather than the
    # old 0.78: that reserved 22% of a 9in canvas (~2in) for a 12pt "3/3",
    # which at this width would eat a third of the plotting area.
    figA.subplots_adjust(right=0.88)
    plt.show()

    # ── Plot B -- horizontal violin of the full per-subject distribution ─
    figB, axB = plt.subplots(figsize=(PAPER_COLUMN_WIDTH, fig_height))
    _add_shading_and_divider(axB)

    violin_width = 0.8  # < 1-unit row spacing so adjacent violins don't overlap
    all_vals = []
    for yi, row in zip(y, ranked_df.itertuples()):
        vals = np.array(list(model_subject_r_acoustic[row.model_tag].values()))
        all_vals.append(vals)

        parts = axB.violinplot([vals], positions=[yi], vert=False, widths=violin_width,
                                showmedians=False, showextrema=False)
        for pc in parts['bodies']:
            pc.set_facecolor(color)
            pc.set_alpha(0.6)

        mean_val = vals.mean()
        sem_val = vals.std() / np.sqrt(len(vals))
        axB.errorbar(mean_val, yi, xerr=sem_val, fmt='o', color='black',
                     markersize=6, capsize=4, linewidth=1.5, zorder=5)

    _add_beats_annotation(axB)

    all_vals = np.concatenate(all_vals)
    lo, hi = all_vals.min(), all_vals.max()
    margin = 0.1 * (hi - lo) if hi > lo else 0.005
    axB.set_xlim(lo - margin, hi + margin)
    # axB.set_title('Acoustic-Only Model Comparison — Subject Distributions', fontsize=13)
    _finish_axes(axB)

    plt.tight_layout()
    figB.subplots_adjust(right=0.88)
    plt.show()

    if linearity_pvals is not None:
        print("\nNon-linear vs. linear significance (acoustic feature set only; paired "
              "permutation test per pair, FDR-corrected across all "
              f"{len(nonlinear_df)}x{len(linear_df)} comparisons):")
        display(format_linearity_pvalue_table(linearity_pvals))

    return stats_df


def plot_model_results(model, n_subjects=20, pickle_folder='baselines'):
    """
    Create a violin plot of the mean CV correlation for the specified model and
    evaluate the statistical significance of adding surprisal features (acoustic vs full).

    Additionally, plot the per-subject mean r (averaged across channels)
    """

    # ── 1. Load all subjects ──────────────────────────────────────────────────────
    r_acoustic_all = []  # will be shape (n_subjects, n_channels)
    r_full_all     = []

    print("="*64)
    print(f'Loading {model} Results')
    print("="*64)
    for sub in range(1, n_subjects + 1):
        try:
            data_acoustic = eelbrain.load.unpickle(f"results/{pickle_folder}/Sub{sub}__{model}__acoustic.pkl")
            data_full     = eelbrain.load.unpickle(f"results/{pickle_folder}/Sub{sub}__{model}__acoustic_and_surprisal.pkl")

            r_acoustic_all.append(data_acoustic['r_per_channel'])
            r_full_all.append(data_full['r_per_channel'])
            print(f"  Sub{sub:02d} loaded")

        except FileNotFoundError:
            print(f"  Sub{sub:02d} missing — skipping")

    if len(r_acoustic_all) == 0:
        raise FileNotFoundError(
            f"No pickles found for model='{model}' under results/{pickle_folder}/ "
            f"(looked for Sub1..Sub{n_subjects}__{model}__{{acoustic,acoustic_and_surprisal}}.pkl). "
            f"Has this model been run into that folder yet?")

    r_acoustic_all = np.array(r_acoustic_all)  # (n_subjects, n_channels)
    r_full_all     = np.array(r_full_all)
    n_subjects     = len(r_acoustic_all)       # update in case any were skipped

    print(f"\nLoaded {n_subjects} subjects, {r_acoustic_all.shape[1]} channels each")

    # ── 2. Per-subject mean r (averaged across channels) ─────────────────────────
    # nanmean guards the zero-variance-channel case where pearsonr returns NaN
    # (see results.py) -- a plain .mean() would let one bad channel NaN out
    # the whole subject.
    r_acoustic_per_sub = np.nanmean(r_acoustic_all, axis=1)  # (n_subjects,)
    r_full_per_sub     = np.nanmean(r_full_all, axis=1)
    r_diff_per_sub     = r_full_per_sub - r_acoustic_per_sub

    # ── 3. Group-level statistics — two-tailed sign-flip permutation test ─────────
    mean_diff, p_val = permutation_test(r_acoustic_per_sub, r_full_per_sub,
                                        n_permutations=10000, two_tailed=True)
    sem_diff = np.nanstd(r_diff_per_sub) / np.sqrt(n_subjects)

    # Per-channel permutation test across subjects + FDR correction
    n_channels    = r_acoustic_all.shape[1]
    p_per_channel = np.array([
        permutation_test(r_acoustic_all[:, ch], r_full_all[:, ch],
                        n_permutations=10000, two_tailed=True)[1]
        for ch in range(n_channels)
    ])
    _, p_fdr = fdrcorrection(p_per_channel)

    sig_label = '***' if p_val < 0.001 else '**' if p_val < 0.01 else '*' if p_val < 0.05 else ''
    print(f"\nGroup-level permutation test (mean r across channels):")
    print(f"  p = {p_val:.4f}  {sig_label}")
    print(f"  Mean Δr = {mean_diff:.4f} ± {sem_diff:.4f} SEM")
    print(f"  Channels significant after FDR (p<0.05): {(p_fdr < 0.05).sum()} / {n_channels}")


    # ── 4. Figure 1 – Violin: group-level acoustic vs full ───────────────────────
    fig, ax = plt.subplots(figsize=(7, 6))

    data   = [r_acoustic_per_sub, r_full_per_sub]
    labels = ['Acoustic\n(envelope + onsets )', 'Full\n(+ surprisal + entropy)']
    colors = ['steelblue', 'darkorange']

    parts = ax.violinplot(data, positions=[1, 2], showmedians=False, showextrema=False)
    for pc, color in zip(parts['bodies'], colors):
        pc.set_facecolor(color)
        pc.set_alpha(0.6)

    # Individual subject points connected by lines
    for i in range(n_subjects):
        ax.plot([1, 2], [r_acoustic_per_sub[i], r_full_per_sub[i]],
                color='gray', alpha=0.4, linewidth=0.8)
        # ax.text(1-0.08,r_acoustic_per_sub[i], f'{r_acoustic_per_sub[i]:.4f}',
        #         fontsize=8, va='center', ha='right', alpha=0.7)
        # ax.text(2 + 0.08, r_full_per_sub[i], f'{r_full_per_sub[i]:.4f}',
        #         fontsize=8, va='center', ha='left', alpha=0.7)

    for i, (d, color) in enumerate(zip(data, colors), start=1):
        jitter = np.random.uniform(-0.04, 0.04, size=len(d))
        ax.scatter(i + jitter, d, color=color, s=40, alpha=0.8,
                edgecolors='white', linewidths=0.5, zorder=4)

    # Mean ± SEM
    for i, d in enumerate(data, start=1):
        mean_val = np.nanmean(d)

        ax.errorbar(i, mean_val, yerr=np.nanstd(d) / np.sqrt(len(d)),
                    fmt='o', color='black', markersize=7, capsize=5, linewidth=2, zorder=5)
        ax.text(i + 0.08, mean_val, f'Mean: {mean_val:.4f}',
                color='black', fontsize=10, fontweight='bold', va='center', ha='left', zorder=6)

    # Significance bracket
    y_bracket = max(r_acoustic_per_sub.max(), r_full_per_sub.max()) + 0.005
    ax.plot([1, 1, 2, 2], [y_bracket - 0.003, y_bracket, y_bracket, y_bracket - 0.003],
            color='black', linewidth=1.2)
    ax.text(1.5, y_bracket + 0.003, f'p = {p_val:.4f}  {sig_label}',
            ha='center', va='bottom', fontsize=11, fontweight='bold')

    ax.set_xticks([1, 2])
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel('Mean CV Correlation (r)', fontsize=12)
    ax.set_title(f'{format_model_name(model)} Encoding Correlation\n(N = {n_subjects} subjects)', fontsize=13)
    ax.axhline(0, color='gray', linewidth=0.8, linestyle='--', alpha=0.5)
    ax.set_xlim(0.4, 2.6)
    plt.tight_layout()
    # plt.savefig('group_violin.png', dpi=150)
    plt.show()

    # ── 5. Figure 2 – Per-subject Δr bar chart ───────────────────────────────────
    fig, ax = plt.subplots(figsize=(12, 4))
    sub_labels = [f'Sub{i+1:02d}' for i in range(n_subjects)]
    colors_bar = ['seagreen' if d > 0 else 'crimson' for d in r_diff_per_sub]

    ax.bar(range(n_subjects), r_diff_per_sub, color=colors_bar, alpha=0.8, edgecolor='white')
    ax.axhline(0,         color='gray',  linewidth=0.8)
    ax.axhline(mean_diff, color='black', linewidth=1.5, linestyle='--',
            label=f'Group mean Δr = {mean_diff:.4f}')
    ax.set_xticks(range(n_subjects))
    ax.set_xticklabels(sub_labels, rotation=45, ha='right', fontsize=9)
    ax.set_ylabel('Δr (full − acoustic)')
    ax.set_title(f'{format_model_name(model)} Per-Subject Improvement from Adding Surprisal + Entropy\n(green = improvement, red = worse)')
    ax.legend()
    plt.tight_layout()
    # plt.savefig('group_delta_r_per_subject.png', dpi=150)
    plt.show()

    # ── 6. Figure 3 – Per-channel group Δr with FDR-corrected significance ───────
    r_diff_per_channel = np.nanmean(r_full_all - r_acoustic_all, axis=0)  # (n_channels,)
    channel_names      = data_full['meta']['channel_names']

    fig, axes = plt.subplots(2, 1, figsize=(16, 7), sharex=True)

    # Top: mean Δr per channel
    colors_ch = ['seagreen' if d > 0 else 'crimson' for d in r_diff_per_channel]
    axes[0].bar(range(n_channels), r_diff_per_channel, color=colors_ch, alpha=0.8, edgecolor='white')
    axes[0].axhline(0, color='gray', linewidth=0.8)
    axes[0].axhline(np.nanmean(r_diff_per_channel), color='black', linestyle='--', linewidth=1.2,
                    label=f'Mean = {np.nanmean(r_diff_per_channel):.4f}')
    axes[0].set_ylabel('Mean Δr across subjects')
    axes[0].set_title(f'{format_model_name(model)} Per-Channel Group Δr (full − acoustic)')
    axes[0].legend()

    # Bottom: -log10(p_fdr) per channel with significance threshold line
    neg_log_p_fdr = -np.log10(np.maximum(p_fdr, 1e-10))
    axes[1].bar(range(n_channels), neg_log_p_fdr, color='mediumpurple', alpha=0.8, edgecolor='white')
    axes[1].axhline(-np.log10(0.05), color='red',    linestyle='--', linewidth=1.2, label='FDR p = 0.05')
    axes[1].axhline(-np.log10(0.01), color='orange', linestyle='--', linewidth=1.2, label='FDR p = 0.01')
    axes[1].set_ylabel('−log₁₀(p_FDR)')
    axes[1].set_title(f'{format_model_name(model)} Per-Channel Significance of Improvement (FDR-corrected permutation test)')
    axes[1].set_xticks(range(n_channels))
    axes[1].set_xticklabels(channel_names, rotation=90, fontsize=7)
    axes[1].legend()

    plt.tight_layout()
    # plt.savefig('group_per_channel.png', dpi=150)
    plt.show()

    # ── 7. Figure 4 – Per-subject correlation, double bar by feature set ─────────
    bar_width = 0.35
    x_sub = np.arange(n_subjects)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x_sub - bar_width / 2, r_acoustic_per_sub, width=bar_width,
           color=colors[0], label=labels[0].replace('\n', ' '), edgecolor='white', linewidth=0.5)
    ax.bar(x_sub + bar_width / 2, r_full_per_sub, width=bar_width,
           color=colors[1], label=labels[1].replace('\n', ' '), edgecolor='white', linewidth=0.5)
    ax.axhline(0, color='gray', linewidth=0.8, linestyle='--', alpha=0.5)
    ax.set_xticks(x_sub)
    ax.set_xticklabels(sub_labels, rotation=45, ha='right', fontsize=9)
    ax.set_ylabel('Mean CV Correlation (r)', fontsize=12)
    ax.set_title(f'{format_model_name(model)} Correlation by Subject and Feature Set', fontsize=13)
    ax.legend()
    plt.tight_layout()
    # plt.savefig('per_subject_by_feature_set.png', dpi=150)
    plt.show()

    # ── 8. Figure 5 – Per-channel correlation, double bar by feature set ─────────
    r_acoustic_per_channel = r_acoustic_all.mean(axis=0)  # (n_channels,)
    r_full_per_channel     = r_full_all.mean(axis=0)
    x_ch = np.arange(n_channels)

    fig, ax = plt.subplots(figsize=(16, 5))
    ax.bar(x_ch - bar_width / 2, r_acoustic_per_channel, width=bar_width,
           color=colors[0], label=labels[0].replace('\n', ' '), edgecolor='white', linewidth=0.5)
    ax.bar(x_ch + bar_width / 2, r_full_per_channel, width=bar_width,
           color=colors[1], label=labels[1].replace('\n', ' '), edgecolor='white', linewidth=0.5)
    ax.axhline(0, color='gray', linewidth=0.8, linestyle='--', alpha=0.5)
    ax.set_xticks(x_ch)
    ax.set_xticklabels(channel_names, rotation=90, fontsize=7)
    ax.set_ylabel('Mean CV Correlation (r)', fontsize=12)
    ax.set_title(f'{format_model_name(model)} Correlation by Channel and Feature Set', fontsize=13)
    ax.legend()
    plt.tight_layout()
    # plt.savefig('per_channel_by_feature_set.png', dpi=150)
    plt.show()


def combine_model_results(models=None, n_subjects=20, pickle_folder='baselines'):
    """
    Aggregate pickle results into a long-format pandas DataFrame with one row
    per subject / model / feature_set / trial / channel combination, so all
    higher-level stats (mean_r, per-trial r, etc.) can be computed afterwards
    via groupby on this single granular table.

    IMPORTANT -- 'r' here is per_trial_r (Pearson r computed trial-by-trial),
    NOT r_per_channel (the whole-session-concatenated Pearson r that
    TRF_*.py/results.build_result reports and that
    combine_model_results_r_per_channel/plot_model_results/
    plot_model_comparison use). These are two different statistics --
    averaging per-trial correlations is not mathematically identical to
    correlating the concatenation, see verify_combine_model_results -- so
    any mean_r derived from this DataFrame will differ slightly from the
    r_per_channel-based figures/tables elsewhere in this notebook. This
    function is kept on per_trial_r deliberately: it's the only one of the
    two statistics with a genuine trial dimension, which every caller here
    needs -- plot_channel_performance's per-channel mean is pooled over
    trials AND subjects (not just subjects), and any per-trial variability
    analysis (e.g. inspecting which trials predict worst) has no equivalent
    once r is collapsed to one whole-session number per channel. Use
    combine_model_results_r_per_channel instead when only the
    whole-session-concatenated statistic is needed (matching Table 1a/1b).

    Parameters
    - models: list or None -> filter to these model names (e.g. ['sklearn_ridge'])
    - n_subjects: int -> maximum subject index to include (1..n_subjects)
    - pickle_folder: str -> folder inside 'results' to search (default 'baselines')

    Returns
    - pd.DataFrame with columns:
        ['subject', 'subject_idx', 'model', 'feature_set', 'trial',
         'channel', 'channel_idx', 'r', 'file_path']
    Files whose pickle has no 'per_trial_r' (e.g. eelbrain.boosting results,
    which only save the whole-session r_per_channel, see results.py) have no
    trial-level r to explode and are skipped with a warning.
    Also saves a combined pickle at results/{pickle_folder}/combined_results.pkl
    """

    results_dir = Path("results") / pickle_folder
    if not results_dir.exists():
        raise FileNotFoundError(f"{results_dir} does not exist")

    pattern = re.compile(r'^(Sub\d+)__(.+?)__(.+?)\.pkl$')
    frames = []

    for pkl_path in sorted(results_dir.rglob("*.pkl")):
        name = pkl_path.name
        m = pattern.match(name)
        if not m:
            # skip files not matching expected pattern
            continue
        subject_str, model_name, feature_set = m.groups()
        try:
            subj_idx = int(re.search(r'\d+', subject_str).group())
        except Exception:
            subj_idx = None

        if models is not None and model_name not in models:
            continue
        if n_subjects is not None and subj_idx is not None and subj_idx > n_subjects:
            continue

        try:
            data = eelbrain.load.unpickle(str(pkl_path))
        except Exception:
            # skip unreadable files
            continue

        per_trial_r = data.get('per_trial_r', None)
        if per_trial_r is None:
            print(f"  [warn] {name}: no per_trial_r (whole-session-only result) — skipping")
            continue
        per_trial_r = np.asarray(per_trial_r)  # (n_trials, n_channels)

        meta = data.get('meta', None) or {}
        channel_names = meta.get('channel_names')
        n_trials, n_channels = per_trial_r.shape
        if channel_names is None or len(channel_names) != n_channels:
            channel_names = list(range(n_channels))
        channel_names = np.asarray(channel_names)

        trial_idx, chan_idx = np.meshgrid(
            np.arange(n_trials), np.arange(n_channels), indexing='ij')

        file_df = pd.DataFrame({
            'subject': subject_str,
            'subject_idx': subj_idx,
            'model': model_name,
            'feature_set': feature_set,
            'trial': trial_idx.ravel(),
            'channel': channel_names[chan_idx.ravel()],
            'channel_idx': chan_idx.ravel(),
            'r': per_trial_r.ravel(),
            'file_path': str(pkl_path),
        })
        frames.append(file_df)

    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=[
        'subject', 'subject_idx', 'model', 'feature_set', 'trial',
        'channel', 'channel_idx', 'r', 'file_path'])

    if 'subject_idx' in df.columns:
        df['subject_idx'] = pd.to_numeric(df['subject_idx'], errors='coerce').astype('Int64')

    # save for later reuse
    out_path = results_dir / "combined_results.pkl"
    try:
        df.to_pickle(out_path)
    except Exception:
        pass

    return df


def combine_model_results_r_per_channel(models=None, n_subjects=20, pickle_folder='baselines'):
    """Aggregate pickle results into a long-format DataFrame keyed off each
    pickle's whole-session-concatenated `r_per_channel` (see results.py)
    instead of `per_trial_r` -- one row per subject / model / feature_set /
    channel, no trial dimension.

    This is the Di Liberto-style statistic proper (concatenate every trial's
    held-out Y_true/Y_pred, then one Pearson r per channel), matching what
    TRF_*.py/results.build_result actually reports and what
    generalization_holdout.analyze_holdout_results.combine_holdout_results
    already uses for the holdout pickles. `combine_model_results` (per_trial_r,
    averaged) is a *different*, only approximately-equal statistic -- see its
    docstring and `verify_combine_model_results` -- so don't mix the two as
    if they were interchangeable inputs to the same table column; use this
    one wherever a "Di Liberto replication" figure needs to be computed on
    the same basis as the rest of that table (e.g.
    generalization_holdout.analyze_holdout_results.build_main_results_table's
    `di_liberto_df` argument).

    Parameters / Returns mirror `combine_model_results`, except columns are
    ['subject', 'subject_idx', 'model', 'feature_set', 'channel',
    'channel_idx', 'r', 'file_path'] (no 'trial'). Pickles missing
    r_per_channel are skipped with a warning (shouldn't happen --
    build_result always sets it).
    """
    results_dir = Path("results") / pickle_folder
    if not results_dir.exists():
        raise FileNotFoundError(f"{results_dir} does not exist")

    pattern = re.compile(r'^(Sub\d+)__(.+?)__(.+?)\.pkl$')
    frames = []

    for pkl_path in sorted(results_dir.rglob("*.pkl")):
        name = pkl_path.name
        m = pattern.match(name)
        if not m:
            # skip files not matching expected pattern
            continue
        subject_str, model_name, feature_set = m.groups()
        try:
            subj_idx = int(re.search(r'\d+', subject_str).group())
        except Exception:
            subj_idx = None

        if models is not None and model_name not in models:
            continue
        if n_subjects is not None and subj_idx is not None and subj_idx > n_subjects:
            continue

        try:
            data = eelbrain.load.unpickle(str(pkl_path))
        except Exception:
            # skip unreadable files
            continue

        r_per_channel = data.get('r_per_channel', None)
        if r_per_channel is None:
            print(f"  [warn] {name}: no r_per_channel -- skipping")
            continue
        r_per_channel = np.asarray(r_per_channel)

        meta = data.get('meta', None) or {}
        channel_names = meta.get('channel_names')
        n_channels = len(r_per_channel)
        if channel_names is None or len(channel_names) != n_channels:
            channel_names = list(range(n_channels))
        channel_names = np.asarray(channel_names)

        file_df = pd.DataFrame({
            'subject': subject_str,
            'subject_idx': subj_idx,
            'model': model_name,
            'feature_set': feature_set,
            'channel': channel_names,
            'channel_idx': np.arange(n_channels),
            'r': r_per_channel,
            'file_path': str(pkl_path),
        })
        frames.append(file_df)

    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=[
        'subject', 'subject_idx', 'model', 'feature_set',
        'channel', 'channel_idx', 'r', 'file_path'])

    if 'subject_idx' in df.columns:
        df['subject_idx'] = pd.to_numeric(df['subject_idx'], errors='coerce').astype('Int64')

    return df


def verify_combine_model_results(combined_df, n_check=10, atol=0.05, seed=42):
    """
    Sanity check for combine_model_results: reloads a random sample of the
    underlying pickle files directly and compares them against combined_df.

      (a) per-channel: mean of combined_df['r'] over trials, per channel,
          vs. that pickle's saved r_per_channel.
      (b) overall: mean of combined_df['r'] over every trial/channel row,
          vs. that pickle's mean_r (r_per_channel.mean()).

    Note this is a closeness check, not an exact-equality one: r_per_channel
    is Pearson r on the whole-session CONCATENATED Y_true/Y_pred (see
    results.py), while combined_df['r'] comes from per_trial_r, computed
    trial-by-trial. Averaging per-trial correlations is not mathematically
    identical to correlating the concatenation, so small differences are
    expected -- this checks they land in the same ballpark, not bit-for-bit.
    """
    rng = np.random.default_rng(seed)
    file_paths = combined_df['file_path'].unique()
    sample = rng.choice(file_paths, size=min(n_check, len(file_paths)), replace=False)

    rows = []
    for fp in sample:
        data = eelbrain.load.unpickle(fp)
        r_per_channel = np.asarray(data['r_per_channel'])
        pickle_mean_r = float(np.nanmean(r_per_channel))

        sub_df = combined_df[combined_df['file_path'] == fp]
        per_channel_mean = sub_df.groupby('channel_idx')['r'].mean().sort_index()

        if len(per_channel_mean) != len(r_per_channel):
            print(f"[MISMATCH] {fp}: {len(per_channel_mean)} channels in "
                  f"combined_df vs {len(r_per_channel)} in pickle -- skipping")
            continue

        channel_abs_diff = np.abs(per_channel_mean.to_numpy() - r_per_channel)
        combined_mean_r = sub_df['r'].mean()

        rows.append({
            'file_path': fp,
            'n_channels': len(r_per_channel),
            'n_trials': sub_df['trial'].nunique(),
            'max_channel_abs_diff': np.nanmax(channel_abs_diff),
            'mean_channel_abs_diff': np.nanmean(channel_abs_diff),
            'pickle_mean_r': pickle_mean_r,
            'combined_mean_r': combined_mean_r,
            'mean_r_abs_diff': abs(combined_mean_r - pickle_mean_r),
        })

    report = pd.DataFrame(rows)
    with pd.option_context('display.max_colwidth', 40):
        print(report.to_string(index=False))

    within_tol = (report['mean_channel_abs_diff'] < atol) & (report['mean_r_abs_diff'] < atol)
    print()
    if within_tol.all():
        print(f"All {len(report)} sampled files within tolerance (atol={atol}).")
    else:
        print(f"{(~within_tol).sum()} / {len(report)} sampled files EXCEED tolerance (atol={atol}):")
        print(report.loc[~within_tol, 'file_path'].to_string(index=False))

    return report


def _resolve_montage_info(channel_names):
    """
    mne.Info with scalp positions for `channel_names`, resolved by trying
    each of _TOPOMAP_CANDIDATE_MONTAGES in turn (the pickle schema doesn't
    save real electrode positions -- see results._build_sensor, the
    eelbrain-Sensor equivalent of this). Raises if no candidate montage
    covers every channel name.
    """
    for montage_name in _TOPOMAP_CANDIDATE_MONTAGES:
        montage = mne.channels.make_standard_montage(montage_name)
        if all(ch in montage.ch_names for ch in channel_names):
            info = mne.create_info(list(channel_names), sfreq=1.0, ch_types='eeg')
            info.set_montage(montage)
            return info
    raise ValueError(
        f"None of the candidate montages {_TOPOMAP_CANDIDATE_MONTAGES} contain "
        f"every channel name in {list(channel_names)}. Add the correct montage "
        f"to _TOPOMAP_CANDIDATE_MONTAGES in analyze_results.py."
    )


def find_example_pngs(model, subject, feature_set='acoustic', pickle_folder='baselines',
                       channel_idx=None):
    """Paths to the PNGs `results.save_result` already wrote alongside a
    given result's pickle -- alignment (raw units), topobutterfly, and
    topoarray -- for paper §4.4 Figures 3/4, so a representative example
    (e.g. from `find_representative_example`) can be displayed directly
    rather than regenerated. `channel_idx=None` looks up whichever channel
    index the alignment PNG for this (model, subject, feature_set) was
    actually saved under (glob match), since it isn't always channel 0.

    Returns a dict {'alignment': Path|None, 'topobutterfly': Path|None,
    'topoarray': Path|None} -- a missing file (e.g. this model/subject
    predates topomap generation, or Y_true/Y_pred was None, as for
    eelbrain.boosting) yields None for that key rather than raising.
    """
    sub_str = subject if isinstance(subject, str) else f"Sub{subject}"
    base_dir = Path("results") / pickle_folder

    if channel_idx is None:
        matches = sorted(base_dir.glob(f"{sub_str}_{feature_set}_{model}_alignment_ch*_raw.png"))
        alignment = matches[0] if matches else None
    else:
        candidate = base_dir / f"{sub_str}_{feature_set}_{model}_alignment_ch{channel_idx}_raw.png"
        alignment = candidate if candidate.exists() else None

    topobutterfly = base_dir / f"{sub_str}_{feature_set}_{model}_topobutterfly.png"
    topoarray = base_dir / f"{sub_str}_{feature_set}_{model}_topoarray_raw.png"

    return {
        'alignment': alignment,
        'topobutterfly': topobutterfly if topobutterfly.exists() else None,
        'topoarray': topoarray if topoarray.exists() else None,
    }


def load_result(model, subject, feature_set='acoustic', pickle_folder='baselines'):
    """Load a single result pickle by (model, subject, feature_set), same
    filename convention as every loader above. `subject` may be an int (2) or
    a string ('Sub2'). Returns the raw result dict (meta, r_per_channel,
    Y_true, Y_pred, ...) -- see results.py's module docstring for the schema.
    """
    sub_str = subject if isinstance(subject, str) else f"Sub{subject}"
    return eelbrain.load.unpickle(f"results/{pickle_folder}/{sub_str}__{model}__{feature_set}.pkl")


def find_representative_example(model, feature_set='acoustic', n_subjects=20,
                                 pickle_folder='baselines'):
    """Pick a (subject, channel) pair for `model`/`feature_set` to use in a
    representative single-trial figure (paper §4.4, Figures 3/4) rather than
    hand-picking one: the subject/channel combination with the single highest
    r_per_channel value across every available subject. Returns
    (subject_idx, channel_name, r_value), or raises FileNotFoundError if no
    pickles exist for this model/feature_set (has it been run into
    `pickle_folder` yet?).
    """
    best = None  # (r, subject_idx, channel_name)
    for sub in range(1, n_subjects + 1):
        try:
            data = load_result(model, sub, feature_set, pickle_folder)
        except FileNotFoundError:
            continue
        r_per_channel = np.asarray(data['r_per_channel'])
        ch_idx = int(np.argmax(r_per_channel))
        r = float(r_per_channel[ch_idx])
        if best is None or r > best[0]:
            best = (r, sub, data['meta']['channel_names'][ch_idx])

    if best is None:
        raise FileNotFoundError(
            f"No pickles found for model='{model}', feature_set='{feature_set}' under "
            f"results/{pickle_folder}/ -- has this model been run into that folder yet?")

    r, sub, channel_name = best
    return sub, channel_name, r


# Representative (subject, channel) example for plot_alignment_rescaled_models
# -- every model in results.DEFAULT_TRF_MODELS independently picked
# Sub16/channel 'C1' via find_representative_example (highest r_per_channel),
# so it's hardcoded here instead of recomputed per model, letting every
# model share one example subject/channel for a fair overlay.
DEFAULT_ALIGNMENT_SUBJECT = 'Sub16'
DEFAULT_ALIGNMENT_CHANNEL = 'C1'

# plot_alignment_rescaled_models' page geometry -- a one-column figure, see
# PAPER_COLUMN_WIDTH above for the sizing rule.
_ALIGNMENT_FIGSIZE = (PAPER_COLUMN_WIDTH, 3.9)           # with the stimulus panel
_ALIGNMENT_FIGSIZE_NO_STIM = (PAPER_COLUMN_WIDTH, 2.8)   # show_stimulus=False
_ALIGNMENT_FONT_SIZE = PAPER_COLUMN_FONT_SIZE
# The legend carries up to ~10 entries (every model, plus the actual-EEG
# trace and the two stimulus traces), so it takes the smaller size: at the
# Per-model line colours for plot_alignment_rescaled_models ONLY -- this
# figure deliberately does not use MODEL_VARIANT_COLORS. That table groups
# models by family (blues for linear, oranges for non-linear), which means
# four models share a hue range and are told apart only by shade; that is
# readable in the dumbbell and line plots it was built for, where each model
# is one marker in its own row, but not here, where eight traces are drawn on
# top of each other over a <1s window and every one of them has to be picked
# out of the tangle individually.
#
# Every model therefore gets an independent hue, and the eight are solved
# (hue held fixed, saturation/value fitted) to land on evenly spaced
# greyscale luminances from 0.055 to 0.615, >=0.08 apart. That spacing is the
# whole point: the traces are drawn solid, so when the paper is printed in
# black and white the grey level is the ONLY thing distinguishing one model
# from another -- there is no dash pattern to fall back on. Consecutive
# luminance levels are also far apart on the hue wheel, so neighbouring greys
# are obviously different colours in the colour version.
#
# 0.055 rather than 0.0 at the dark end leaves the recorded-EEG trace, drawn
# solid black at twice the width, a little headroom of its own.
#
# Adding a ninth model means re-solving the whole ramp, not appending to it.
_ALIGNMENT_MODEL_COLORS = {
    'boosting': "#0032b2",            # navy     greyscale 0.055
    'sklearn_ridge': "#d00019",       # crimson  greyscale 0.135
    'mne_ridge': "#009506",           # green    greyscale 0.215
    'conv_linear': "#2696fe",         # blue     greyscale 0.295
    'conv_nonlinear': "#ff6be7",      # magenta  greyscale 0.375
    'conv_simple': "#fe9b63",         # orange   greyscale 0.455
    'transformer_attn': "#00d7d7",    # cyan     greyscale 0.535
    'transformer_simple': "#fec600",  # yellow   greyscale 0.615
}

# full 14pt those rows push the panels out of a one-column aspect.
_ALIGNMENT_LEGEND_FONT_SIZE = PAPER_COLUMN_SMALL_FONT_SIZE
_ALIGNMENT_LEGEND_NCOL = 4
# Fraction of the figure height reserved below the panels for that legend.
_ALIGNMENT_LEGEND_HEIGHT = 0.2
_ALIGNMENT_DPI = PAPER_COLUMN_DPI


def plot_alignment_rescaled_models(save_dir, models=None,
                                    subject=DEFAULT_ALIGNMENT_SUBJECT,
                                    channel=DEFAULT_ALIGNMENT_CHANNEL,
                                    feature_set='acoustic', pickle_folder='baselines',
                                    sfreq=res.DEFAULT_SFREQ, raw_units=True, n_seconds=0.7,
                                    show_stimulus=True):
    """Predicted-vs-actual EEG alignment plot like results.plot_alignment_rescaled,
    but with every model in `models` overlaid on one chart instead of one plot
    per model -- consolidates what used to be a per-model loop (one call to
    results.plot_alignment_rescaled per model) into a single comparison
    figure. Loads each model's saved result pickle via load_result, same
    filename convention as results.py's plot_topoarray/plot_topobutterfly.

    subject/channel default to Sub16/'C1' (DEFAULT_ALIGNMENT_SUBJECT/
    _CHANNEL) -- the representative example every model in
    results.DEFAULT_TRF_MODELS independently converged on via
    find_representative_example (highest r_per_channel), hardcoded here
    rather than recomputed per model so every model plots the same example.

    channel : channel *name* (e.g. 'C1', 'Fz'), looked up per model against
        that model's own meta['channel_names'] rather than assumed to be at
        a fixed index -- so the name stays correct even if two models'
        channel orderings ever differ.

    Note on the plotted window: Y_true/Y_pred are the concatenated held-out
    predictions across all of this subject's trials, and this always plots
    samples [0, n_seconds*sfreq) of that concatenation -- since
    trial_boundaries[0] always starts at sample 0 and every trial is far
    longer than n_seconds, this is always trial 1's opening n_seconds, never
    a later trial or a window chosen for how well it demonstrates model fit.

    show_stimulus : if True, add a subplot below (sharing the time axis) with
        this subject's trial-1 acoustic envelope and onset-strength signal
        (the SAME window as the EEG traces above), as bold dashed/dash-dot
        lines. Neither is a calibrated physical unit (this dataset's
        precomputed envelope isn't in dB SPL or similar, and 'onsets' is its
        first difference), so units are labeled 'a.u.' -- EXCEPT the
        envelope when raw_units=False: it's shown truly per-trial z-scored
        (via utils.zscore_trials, the same call the training pipeline uses)
        and labeled 'z-score' instead. 'onsets' fails that same function's
        sparsity threshold (it's ~75%+ zeros) and is passed through
        unscaled regardless of raw_units, so its label stays 'a.u.' even
        when raw_units=False -- it is genuinely never z-scored by the model.

        Two more things are drawn from the same raw audio: a light-grey
        "shadow" of the actual waveform for this trial's song (read from
        config.paths.wav_dir via soundfile, at its own native sample rate --
        NOT resampled to 64 Hz, which would filter away virtually the whole
        audible spectrum and just look like a second envelope copy),
        amplitude-scaled to this panel's envelope peak purely for visual
        alignment, so you can see what the envelope traces the peaks of; and
        a thin dotted vertical line (on both panels) at each note onset,
        detected directly from that same waveform (rectify, ~10ms moving-
        average smooth, positive derivative, peak-pick) rather than from
        'onset_surprisal' (IDyOM/MIDI-derived onset times, which can drift a
        few ms out of alignment with the actually-rendered audio). Both are
        only available when config.stimulus_source_type == 'mat' (true for
        this dataset); skipped with a printed message otherwise. There is no
        axis grid -- a horizontal line at 0 and the onset markers above serve
        as the only reference lines.

    Rescaling: like results.plot_alignment_rescaled, each model's own gain is
    std(Y_true) / std(Y_pred) over the plotted window. But instead of
    rescaling each model's trace to its own gain (which would flatten every
    curve to the same amplitude and hide how much rescaling each model
    actually needed), every model's predicted trace here is scaled by ONE
    shared gain -- the mean of the per-model gains -- so the *relative*
    amplitude differences between models remain visible in the comparison.

    The legend intentionally omits each model's r: this is one 0.7s clip of
    one trial, illustrative rather than quantitative, and its r would not
    match (and could be mistaken for) that model's real whole-session
    r_per_channel reported elsewhere. Both panels' entries share a single
    horizontal legend below the figure rather than one per-axes legend off
    to the right, so the figure's width is set by its axes and not by the
    longest model name.

    Page size: this is drawn for ONE column of a two-column paper -- see
    _ALIGNMENT_FIGSIZE / _ALIGNMENT_FONT_SIZE / _ALIGNMENT_DPI for the
    geometry and the reasoning behind it.

    Black-and-white printing: every trace in the top panel is solid, so the
    grey level a colour converts to is the only thing telling one model from
    another once the paper is printed. The models are therefore coloured from
    _ALIGNMENT_MODEL_COLORS -- a palette built for this figure alone, eight
    independent hues solved onto evenly spaced greyscale luminances -- and NOT
    from MODEL_VARIANT_COLORS, which groups models by family and so gives four
    of them near-identical greys. The recorded EEG is set apart by weight
    instead (2.5pt against 1.3pt), which reads in greyscale as well as in
    colour. The stimulus panel below keeps its dashed envelope and dash-dot
    onset traces: there are only two of them, they never overlap the EEG
    traces, and the line style distinguishes them from the raw-audio backdrop
    they sit on.

    Models with no saved pickle (or no Y_true/Y_pred) for (subject,
    feature_set) are skipped with a printed warning, so one missing run
    doesn't block the rest of the comparison.
    """
    if models is None:
            models = ['boosting', 'sklearn_ridge', 'mne_ridge', 'conv_linear', 'conv_nonlinear', 'conv_simple', 'transformer_attn', 'transformer_simple' ]

    # Loaded once and reused for every model's z-score inversion below (and
    # for the stimulus overlay), instead of each res._invert_zscore call
    # separately re-reading this subject's raw EEG from disk.
    raw_trials = res._reload_raw_eeg_trials(subject) if (raw_units or show_stimulus) else None

    per_model = {}  # model -> (pred_plot, gain)
    true_plot = None
    for model in models:
        try:
            result = load_result(model, subject, feature_set, pickle_folder)
        except FileNotFoundError:
            print(f"[plot_alignment_rescaled_models] skipping {model}: no saved pickle for "
                  f"{subject}/{feature_set}")
            continue
        Y_true, Y_pred = result['Y_true'], result['Y_pred']
        if Y_true is None or Y_pred is None:
            print(f"[plot_alignment_rescaled_models] skipping {model}: no Y_true/Y_pred saved")
            continue

        meta = result['meta']
        try:
            ch = meta['channel_names'].index(channel)
        except ValueError:
            print(f"[plot_alignment_rescaled_models] skipping {model}: channel '{channel}' "
                  f"not in this result's channel_names")
            continue
        n_plot = min(len(Y_true), int(n_seconds * sfreq))

        # Ground truth is identical across models for the same subject, so
        # invert/slice it only once instead of redundantly re-inverting per
        # model.
        if true_plot is None:
            true_full = (res._invert_zscore(Y_true, meta['trial_boundaries'], subject, raw_trials=raw_trials)
                         if raw_units else Y_true)
            true_plot = true_full[:n_plot, ch]

        Y_pred = (res._invert_zscore(Y_pred, meta['trial_boundaries'], subject, raw_trials=raw_trials)
                  if raw_units else Y_pred)
        pred_plot = Y_pred[:n_plot, ch]
        pred_std = pred_plot.std()
        gain = true_plot.std() / pred_std if pred_std > 0 else 1.0
        per_model[model] = (pred_plot, gain)

    if not per_model:
        return None

    shared_gain = float(np.mean([gain for _, gain in per_model.values()]))
    unit_label = 'Microvolts (μV)' if raw_units else 'z-score'
    n_plot = len(true_plot)
    t_plot = np.arange(n_plot) / sfreq

    # Stimulus gets its own subplot below, sharing the time axis, rather than
    # a second y-axis on the same panel -- easier to read when the EEG and
    # stimulus traces are on very different scales.
    if show_stimulus:
        fig, (ax, ax_stim) = plt.subplots(
            2, 1, figsize=_ALIGNMENT_FIGSIZE, sharex=True,
            gridspec_kw={'height_ratios': [3, 1]})
    else:
        fig, ax = plt.subplots(figsize=_ALIGNMENT_FIGSIZE_NO_STIM)
        ax_stim = None

    # The recorded trace is set apart by weight, not by style: every line in
    # this panel is solid, so at 2.5pt against the models' 1.3pt it is the
    # only heavy one, which survives greyscale as readily as colour.
    ax.plot(t_plot, true_plot, color='black', lw=2.5, label='Actual EEG', zorder=10)

    # Eight predicted traces overlaid on one 0.9s clip, all solid, so in a
    # black-and-white print the grey level is the only thing separating one
    # model from the next -- hence the purpose-built, luminance-spaced
    # _ALIGNMENT_MODEL_COLORS rather than the family-grouped
    # MODEL_VARIANT_COLORS. Drawn at 1.3pt/alpha 0.95 rather than the old
    # 1.1/0.85: eight overlapping traces need the extra ink to stay separable
    # once the figure is scaled down to one column.
    for i, (model, (pred_plot, gain)) in enumerate(per_model.items()):
        ax.plot(t_plot, pred_plot * shared_gain,
                color=_ALIGNMENT_MODEL_COLORS.get(model, 'gray'),
                lw=1.3, alpha=0.95,
                label=format_model_name(model))

    ax.set_ylabel(unit_label, fontsize=_ALIGNMENT_FONT_SIZE)
    ax.tick_params(labelsize=_ALIGNMENT_FONT_SIZE)
    # The shared 1e-5 exponent matplotlib factors out of the y ticks is its
    # own text artist, and doesn't follow tick_params' label size.
    ax.yaxis.get_offset_text().set_fontsize(_ALIGNMENT_FONT_SIZE)
    # ax.set_title(
        # f'Predicted vs Actual EEG  ·  {subject}, channel {channel}  ·  {feature_set}\n'
        # f'(every predicted trace rescaled ×{shared_gain:.1f}, the mean of each model\'s own gain)'
        # )
    print(
        f'Predicted vs Actual EEG  ·  {subject}, channel {channel}  ·  {feature_set}\n'
        f'(every predicted trace rescaled ×{shared_gain:.1f}, the mean of each model\'s own gain)')
    ax.axhline(0, color='grey', lw=0.8, alpha=0.6, zorder=0)
    # Legend deliberately NOT drawn per-axes off to the right: that layout
    # sets the figure's width by the longest model name, which is what made
    # this figure too wide to drop into one paper column. Both panels' entries
    # go into a single horizontal legend under the figure instead -- see the
    # fig.legend call at the end.

    # Trial 1's own envelope/onsets, same [0, n_plot) window as the EEG
    # traces above (see the "plotted window" docstring note) -- colors 8/9
    # of tab10, deliberately past the model loop's cmap(i % 10) range (at
    # most 8 models today) so these never collide with a model's color.
    if ax_stim is not None:
        plt.setp(ax.get_xticklabels(), visible=False)

        if raw_units:
            stim_trial0 = raw_trials[0]
            envelope_unit = 'a.u.'
        else:
            # utils.zscore_trials applies the SAME per-trial z-scoring the
            # model actually saw. 'onsets' fails its sparsity threshold
            # (mostly zeros -- see zscore_trials's docstring) and is passed
            # through unscaled either way, so only envelope actually differs
            # here; onsets is intentionally not labeled "z-score" below.
            stim_trial0 = utils.zscore_trials(
                raw_trials, feature_keys=['envelope', 'onsets'], subject=subject)[0]
            envelope_unit = 'z-score'
        envelope = stim_trial0['envelope'][:n_plot]
        onsets = stim_trial0['onsets'][:n_plot]

        # Raw audio waveform as a light-grey backdrop, showing what the
        # envelope above is tracing the peaks of. Plotted at its own native
        # sample rate (not downsampled to 64 Hz, which would filter out
        # virtually the whole audible spectrum and just look like a second
        # copy of the envelope) over the same [0, n_plot/sfreq) seconds,
        # amplitude-scaled to this panel's envelope peak purely for visual
        # alignment -- not a real physical-unit conversion.
        onset_times = np.array([])
        try:
            from config import load_config
            audio_config = load_config()
            if audio_config.stimulus_source_type == 'mat':
                song_id = audio_config.trial_to_song_id[1]  # trial 0 -> event marker 1
                wav_path = audio_config.paths.wav_dir / f"{song_id}.wav"
                audio, audio_sr = sf.read(str(wav_path), always_2d=False)
                if audio.ndim > 1:
                    audio = audio.mean(axis=1)
                n_audio = int(round(n_plot / sfreq * audio_sr))
                audio_slice = audio[:n_audio]
                t_audio = np.arange(len(audio_slice)) / audio_sr
                peak = np.abs(audio_slice).max()
                audio_scaled = audio_slice * (envelope.max() / peak) if peak > 0 else audio_slice
                ax_stim.plot(t_audio, audio_scaled, color='lightgrey', lw=0.5, alpha=0.9,
                             zorder=0)

                # Note onsets detected directly from the raw waveform itself,
                # rather than from 'onset_surprisal' (IDyOM/MIDI-derived,
                # which can drift a few ms out of alignment with the actual
                # rendered audio -- confirmed on this trial). Amplitude-flux
                # onset detection: rectify, smooth with a ~10ms moving
                # average to get an amplitude envelope, take its positive
                # derivative ("flux"), then peak-pick with a minimum spacing
                # so closely-spaced flux ripples don't produce duplicate
                # onsets. Detected over a 1s-padded window for filter
                # warm-up/context, then clipped to the plotted window.
                context_end = min(len(audio), int((n_plot / sfreq + 1.0) * audio_sr))
                seg = audio[:context_end]
                win = max(1, int(round(0.010 * audio_sr)))
                smoothed = np.convolve(np.abs(seg), np.ones(win) / win, mode='same')
                flux = np.diff(smoothed, prepend=smoothed[0]).clip(min=0)
                min_distance = int(round(0.12 * audio_sr))
                threshold = flux.max() * 0.15
                if threshold > 0:
                    peaks, _ = find_peaks(flux, height=threshold, distance=min_distance)
                    onset_times = peaks[peaks / audio_sr <= n_plot / sfreq] / audio_sr
            else:
                print("[plot_alignment_rescaled_models] skipping raw waveform backdrop: "
                      f"stimulus_source_type={audio_config.stimulus_source_type!r} not supported "
                      "(only 'mat' is)")
        except (FileNotFoundError, KeyError) as e:
            print(f"[plot_alignment_rescaled_models] skipping raw waveform backdrop: {e}")

        # Vertical marker at each detected onset, on both panels so
        # onset-locked EEG responses can be read directly against the model
        # predictions above.
        for j, ot in enumerate(onset_times):
            ax_stim.axvline(ot, color='dimgrey', linestyle=':', lw=1.0, alpha=0.6, zorder=1)
            ax.axvline(ot, color='dimgrey', linestyle=':', lw=1.0, alpha=0.4, zorder=0)

        ax_stim.plot(t_plot, envelope, color='#4A4A4A', lw=2.0, linestyle='--', alpha=0.9,
                     zorder=2, label=f'Envelope')
        ax_stim.plot(t_plot, onsets, color='#8A7968', lw=2.0, linestyle='-.', alpha=0.9,
                     zorder=2, label='Onset')
        ax_stim.set_ylabel('Stimulus\namplitude', fontsize=_ALIGNMENT_FONT_SIZE)
        ax_stim.set_xlabel('Time (s)', fontsize=_ALIGNMENT_FONT_SIZE)
        ax_stim.tick_params(labelsize=_ALIGNMENT_FONT_SIZE)
        ax_stim.axhline(0, color='grey', lw=0.8, alpha=0.6, zorder=0)
    else:
        ax.set_xlabel('Time (s)', fontsize=_ALIGNMENT_FONT_SIZE)

    # One legend for the whole figure, laid out horizontally below both
    # panels, so the figure's width is set by its axes rather than by the
    # legend (see the note next to the EEG panel above). Handles are taken
    # from both axes in draw order: actual EEG, then each model, then the
    # stimulus traces.
    handles, labels = ax.get_legend_handles_labels()
    if ax_stim is not None:
        stim_handles, stim_labels = ax_stim.get_legend_handles_labels()
        handles += stim_handles
        labels += stim_labels
    fig.legend(handles, labels, loc='lower center', ncol=_ALIGNMENT_LEGEND_NCOL,
               fontsize=_ALIGNMENT_LEGEND_FONT_SIZE, frameon=False,
               bbox_to_anchor=(0.5, 0), handlelength=1.8, columnspacing=1.2)
    plt.tight_layout(rect=(0, _ALIGNMENT_LEGEND_HEIGHT, 1, 1))
    suffix = '_raw' if raw_units else ''
    suffix += '_stim' if show_stimulus else ''
    fname = save_dir / f"{subject}_{feature_set}_all_models_alignment_ch{channel}{suffix}_rescaled.png"
    plt.savefig(fname, dpi=_ALIGNMENT_DPI, bbox_inches='tight')
    plt.close(fig)
    return fname


def plot_channel_performance(models, n_subjects=20, pickle_folder='baselines',
                              feature_set='acoustic', sort_by_r=False,
                              topomap_cmap='viridis'):
    """
    For each model in `models`, plot a bar chart of channel name (x-axis) vs.
    mean Y_pred/Y_true correlation (y-axis), averaged across every subject and
    every trial for that model, plus a scalp topomap of the same per-channel
    means -- one figure per model. Useful for spotting channels that
    consistently predict better (or worse) regardless of subject, e.g.
    auditory electrodes outperforming frontal ones, and whether that pattern
    is spatially coherent (clustered over one region) rather than scattered.

    Uses each pickle's 'per_trial_r' array (n_trials, n_channels), so the
    per-channel mean here is an average of per-trial correlations, same basis
    as combine_model_results/verify_combine_model_results -- NOT r_per_channel
    (the whole-session-concatenated Pearson r used by plot_model_results/
    plot_model_comparison/combine_model_results_r_per_channel elsewhere in
    this notebook). The two statistics are only approximately equal (see
    verify_combine_model_results), so this figure's per-channel means will
    differ slightly from anything computed off r_per_channel. per_trial_r is
    kept here deliberately: this plot pools over BOTH trials and subjects
    (`stacked = np.concatenate(all_r, axis=0)` below), which needs a real
    trial dimension to pool over -- r_per_channel has already collapsed each
    subject to one number per channel, with no per-trial spread left to
    combine with other subjects' trials into a single subjects x trials
    distribution per channel.

    The topomap uses `topomap_cmap` (sequential, default 'viridis') rather
    than the red/white/blue diverging colormap used by the actual-vs-predicted
    ERP topoplots elsewhere in the notebook (plot_topoarray/plot_topobutterfly
    in results.py), so the two aren't visually confused -- those show signed
    signal amplitude, this shows a mean correlation.

    Parameters
    - models: list of model names to plot (e.g. ['sklearn_ridge', 'conv_nonlinear'])
    - n_subjects: max subject index to include (1..n_subjects)
    - pickle_folder: folder inside 'results' to search (default 'baselines')
    - feature_set: which condition to plot, 'acoustic' or 'acoustic_and_surprisal'
    - sort_by_r: if True, order the BAR CHART's bars by descending mean r so
      the strongest channels are easy to read off; if False, keep the
      pickle's channel order. Does not affect the topomap, which is always
      plotted in true scalp position regardless of this setting.
    - topomap_cmap: matplotlib colormap name for the topomap heatmap
    """
    for model in models:
        all_r = []  # list of (n_trials, n_channels) arrays, one per subject
        channel_names = None

        for sub in range(1, n_subjects + 1):
            try:
                data = eelbrain.load.unpickle(
                    f"results/{pickle_folder}/Sub{sub}__{model}__{feature_set}.pkl")
            except FileNotFoundError:
                continue

            per_trial_r = data.get('per_trial_r', None)
            if per_trial_r is None:
                continue  # whole-session-only result (e.g. boosting) -- no trial-level r

            all_r.append(np.asarray(per_trial_r))
            if channel_names is None:
                channel_names = np.asarray(data['meta']['channel_names'])

        if not all_r:
            print(f"[warn] {model}: no per_trial_r data found for feature_set='{feature_set}' -- skipping")
            continue

        stacked = np.concatenate(all_r, axis=0)  # (total_trials_across_subjects, n_channels)
        mean_r = np.nanmean(stacked, axis=0)
        sem_r = np.nanstd(stacked, axis=0) / np.sqrt(stacked.shape[0])

        if sort_by_r:
            order = np.argsort(mean_r)[::-1]
        else:
            order = np.arange(len(mean_r))
        plot_channels = channel_names[order]
        plot_mean = mean_r[order]
        plot_sem = sem_r[order]

        fig, (ax_bar, ax_topo) = plt.subplots(
            1, 2, figsize=(20, 5), gridspec_kw={'width_ratios': [3, 1]})

        colors = ['seagreen' if v > 0 else 'crimson' for v in plot_mean]
        ax_bar.bar(range(len(plot_channels)), plot_mean, yerr=plot_sem,
                   color=colors, alpha=0.8, edgecolor='white', linewidth=0.5, capsize=2)
        ax_bar.axhline(0, color='gray', linewidth=0.8, linestyle='--', alpha=0.5)
        ax_bar.set_xticks(range(len(plot_channels)))
        ax_bar.set_xticklabels(plot_channels, rotation=90, fontsize=7)
        ax_bar.set_ylabel('Mean r (across subjects & trials)', fontsize=11)
        ax_bar.set_title(
            f'{format_model_name(model)} — Per-Channel Correlation ({feature_set}, N={len(all_r)} subjects)',
            fontsize=12)

        # ── Scalp topomap of the same per-channel means, true channel order/
        # position (independent of sort_by_r) ─────────────────────────────
        try:
            info = _resolve_montage_info(channel_names)
            im, _ = mne.viz.plot_topomap(
                mean_r, info, axes=ax_topo, cmap=topomap_cmap,
                vlim=(mean_r.min(), mean_r.max()), sensors=True, contours=6, show=False)
            cbar = plt.colorbar(im, ax=ax_topo, fraction=0.046, pad=0.06)
            cbar.set_label('Mean r', fontsize=9)
            ax_topo.set_title('Scalp map', fontsize=11)
        except ValueError as e:
            ax_topo.axis('off')
            ax_topo.text(0.5, 0.5, f"topomap unavailable:\n{e}",
                         ha='center', va='center', fontsize=8, wrap=True,
                         transform=ax_topo.transAxes)

        plt.tight_layout()
        plt.show()
