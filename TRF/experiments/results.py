"""
results.py — shared pickle output schema and filename convention for the TRF
experiment scripts in experiments/.

This intentionally contains no model-fitting or evaluation logic (see
EVALUATION_NOTES.md for that — LOOCV harnesses, alpha selection, and
lag-matrix construction stay in each script since they differ per model
family). It only standardizes what gets written to disk once a script has
already produced its own Y_pred/Y_true/weights, so every pickle in
the run's save_dir has the same shape regardless of which script produced it.
That's what makes cross-model notebook analysis (avg_trf.ipynb,
correlation_plot.ipynb) possible without per-script loading code.

Filename convention
--------------------
    {subject}__{model_family}[_{variant}]__{feature_set}.pkl
e.g. Sub10__sklearn_ridge__acoustic.pkl
     Sub10__conv__nonlinear__acoustic_and_surprisal.pkl   (variant kept distinct)

Replaces the old `Sub10_['envelope', 'onsets']_sklearn_ridge_acoustic_data.pkl`
scheme, which embedded the raw Python list repr of feature_keys in the
filename. feature_keys now live in meta['feature_keys'] instead.

Pickle schema
-------------
    {
      'meta': {
          'subject', 'subject_type', 'feature_set', 'feature_keys',
          'model_family', 'model_variant', 'channel_names',
          'trial_boundaries',   # list[(start, end)] into Y_pred/Y_true per trial
          'best_alpha', 'date_run', ...any extra_meta passed in
      },
      'r_per_channel':    (n_channels,) ndarray — whole-session concatenated-holdout r
      'per_trial_r':      (n_trials, n_channels) ndarray
      'Y_pred', 'Y_true': (T_total, n_channels) float32 ndarray — always saved,
                          every model. float32 (not float64): a full-precision
                          pair runs ~300MB/file, which multiplies to 50-100+ GB
                          across 20 subjects x 2 feature_sets x ~6 model/variants;
                          float32 halves that and is still far finer than the
                          64 Hz EEG signal's actual precision. Correlations in
                          this file are computed before downcasting.
      'weights':          (n_channels, n_lags, n_features) ndarray or None
                          (ridge/conv 'linear'/'separable'); for 'boosting' a
                          dict {'predictor_order', 'h_by_predictor': {name:
                          (n_time, n_sensor) ndarray}, 'h_time'} instead --
                          see TRF_boosting.extract_weights and
                          results._build_weight_ndvars.
      'alpha_selection':  dict {alpha: mean_cv_r} or None   (ridge only)
      'training_history': dict of per-epoch arrays or None (conv only)
    }
"""
import pickle
from datetime import date

import numpy as np
from scipy.stats import pearsonr

import matplotlib
matplotlib.use('Agg')   # non-interactive backend; safe on headless machines
import matplotlib.pyplot as plt
import eelbrain

from model_names import MODEL_DISPLAY_NAMES
# frame=False: skip eelbrain's wx-backed GUI figure frame (only used for
# interactive extras like clipboard-copy; irrelevant here since every plot
# call already passes show=False). Without this, eelbrain still tries to
# open that wx frame regardless of matplotlib's backend, which is fatal
# (SIGTRAP, no catchable exception) when triggered from a non-main thread --
# e.g. generalization_holdout/run_common.py's concurrent multi-spec sweep
# (ThreadPoolExecutor, max_workers > 1) calling save_holdout_result from a
# worker thread. matplotlib.use('Agg') above does NOT cover this -- it only
# selects matplotlib's own canvas backend, not eelbrain's separate wx frame
# wrapper.
eelbrain.configure(frame=False)

DEFAULT_SFREQ = 64
DEFAULT_CHANNEL_IDX = 0

# Mirrors the tmin/tmax receptive-field convention shared by every config.yaml
# in this project (-0.1 / 0.6 s, i.e. a 700 ms window) -- used as the ERP
# window length for the grand-average topo plots below, not as a literal
# pre-stimulus slice (see _grand_average_ndvars).
DEFAULT_TMIN = -0.1
DEFAULT_TMAX = 0.600

# Tried in order to reconstruct sensor positions from meta['channel_names']
# alone (no montage/positions are saved in the pickle). biosemi64 is
# confirmed correct for the OpenMIIR dataset (config_openmiir.yaml); the
# others cover datasets loaded via _load_eeg_from_edf/_load_eeg_from_mat
# whose channel naming hasn't been verified against a standard montage.
_CANDIDATE_MONTAGES = ['biosemi64', 'standard_1020', 'standard_1005']
_TOPOARRAY_TIME_FRACTIONS = (0.15, 0.5, 0.85)  # fractions of window duration

# Lag the scalp topomaps in plot_topoarray_models are taken at by default
# (T+200 ms), i.e. the classic auditory-TRF late component, well inside the
# DEFAULT_TMIN..DEFAULT_TMAX window above.
DEFAULT_TOPO_TIME = 0.200

# plot_topoarray_models' per-row raster size, in inches. Deliberately small
# relative to that function's font sizes: the figure is meant to be dropped
# into one column of a two-column paper, so the PNG gets scaled down and the
# type has to survive it (see the function for the full sizing note).
_TOPOARRAY_MODELS_AXH = 1.0
_TOPOARRAY_MODELS_AXW = 2.6
# ...and the dpi its PNG is rendered at. The figure is small on purpose, so
# the pixels have to come from resolution rather than from size: 300 dpi
# keeps it sharp once a paper scales it to ~3.4in wide.
_TOPOARRAY_MODELS_DPI = 300
# Most sensor names one raster row can label without them colliding.
_TOPOARRAY_MODELS_MAX_YTICKS = 4
# Colormap for plot_topoarray_models' rasters and topomaps: eelbrain's own
# default red/white/blue, named explicitly rather than left implicit so that
# the colorbar below is built from the same map the panels use.
#
# Chosen for the colour version, with a known cost in print. 'xpolar' is a
# diverging map, symmetric in lightness about zero, so a strong positive
# weight and an equally strong negative one convert to the SAME mid-grey in
# black and white -- peaks and troughs are not distinguishable by tone. That
# is a property of greyscale, not a tuning problem: one channel (lightness)
# plus a white midpoint forces lightness to peak at zero and fall off both
# ways, making tone -> value two-to-one. No vmin/vmax, contrast or colorbar
# setting recovers it.
#
# What does carry sign in print is the contours: matplotlib draws negative
# levels dashed and positive levels solid (see _TOPOARRAY_MODELS_CONTOUR_
# LEVELS), so a reader with a greyscale copy reads polarity off the outline
# style of the strong blobs. That only works where a contour falls, so the
# contours and the colorbar are load-bearing here rather than decorative --
# don't switch them off for this colormap.
#
# If a greyscale-proof version is ever needed, pass a colormap that is
# monotonic in lightness across the signed range instead: 'magma' (widest
# greyscale span, 0.00..0.95) or 'cividis' (narrower at 0.02..0.79, but
# optimised for deuteranopia). Those read dark = trough, light = peak
# everywhere, at the cost of a mid-tone rather than white at zero.
_TOPOARRAY_MODELS_CMAP = 'xpolar'
# Exponent warping the colormap's value -> colour mapping (see
# _contrast_cmap). 1.0 is a plain linear ramp -- a no-op, and the default,
# because _TOPOARRAY_MODELS_CMAP ('xpolar') already builds the steepening in:
# that is what distinguishes it from eelbrain's plain 'polar', and stacking a
# second warp on top drives most of the figure to fully saturated red or blue
# and loses exactly the gradation the map is being used for.
#
# The knob exists for the monotonic colormaps mentioned above, which do need
# it: the weights are piled up at zero (across the plotted models, predictors
# and sensors, half of all cells sit within |0.07| of the shared vmax and 75%
# within |0.18|), so a linear ramp through a map with a mid-tone centre leaves
# nearly everything in a narrow band either side of the midpoint. With
# 'xpolar' those same cells land in the pale near-white part of the map and
# stay legible without any warp. 0.75 is a reasonable middle setting if a bit
# more separation near zero is wanted here.
_TOPOARRAY_MODELS_CONTRAST = 1.0
# Iso-level contours drawn over every raster and topomap, in units of vmax:
# they outline the strong peaks and strong troughs, a magnitude cue that
# survives greyscale and any colormap. Deliberately NOT including 0 -- most of
# each raster sits near zero, so a zero contour traces every noise sign-flip
# and fills the panel with wandering lines rather than marking anything.
_TOPOARRAY_MODELS_CONTOUR_LEVELS = (-0.5, 0.5)
# Height (inches) and width (as a fraction of the assembled figure's width) of
# the shared colorbar pasted under the columns.
_TOPOARRAY_MODELS_CBAR_H = 1.5
_TOPOARRAY_MODELS_CBAR_W_FRAC = 0.55

# Default model families for the multi-model topo weight plots below. These
# are the combined model_family[_variant] tags baked into each pickle's
# filename (see result_filename / analyze_results.load_result).
DEFAULT_TRF_MODELS = ['boosting', 'mne_ridge', 'conv_linear', 'conv_nonlinear', 'transformer_attn']

# Display names for plot_topoarray_models' per-predictor blocks.
_PREDICTOR_DISPLAY_NAMES = {'envelope': 'Envelope', 'onsets': 'Onset'}


def _reload_raw_eeg_trials(subject):
    """Reload `subject`'s preprocessed-but-NOT-z-scored EEG trials (pipeline
    steps 1-6: LPF -> downsample -> HPF -> strip padding, no step-7 z-scoring)
    straight from disk, for recovering raw-microvolt units in plots.

    The z-scored Y_true/Y_pred saved in the pickle carry no record of the
    per-trial mean/std that produced them (see module docstring: the schema
    is intentionally just meta/r/Y_pred/Y_true/weights/...), so there is
    nothing to invert with from the pickle alone. This re-runs config.yaml's
    same subject-level load + steps 1-6 (deterministic, not affected by
    feature_set) to recompute those statistics on demand.

    This is the one deliberate exception to this module's no-pipeline-
    dependency design (see module docstring) -- only reached when a caller
    passes raw_units=True, and it requires the same raw EEG on disk (and the
    same config.yaml) that produced the pickle in the first place.
    """
    from config import load_config
    import utils as pipeline_utils
    from dataset import PreparedSubject

    config = load_config()
    eeg_path = config.paths.eeg_dir / config.eeg_filename_pattern.format(subject=subject)
    eeg_data = pipeline_utils.load_subject_raw_eeg(
        eeg_path, subject, config.trial_to_stimulus.get(subject))
    prepared = PreparedSubject(subject, eeg_data, config)
    return prepared._trials_raw


def _invert_zscore(Y, trial_boundaries, subject, raw_trials=None):
    """Map a z-scored (T_total, n_channels) array (Y_true or Y_pred) back to
    raw microvolts, trial by trial: raw = z * std + mean, using each trial's
    own mean/std recomputed from the un-z-scored EEG (see
    _reload_raw_eeg_trials). Y_pred is inverted with the SAME per-trial
    mean/std as Y_true (its own trial's ground-truth statistics), since Y_pred
    is a prediction of that trial's z-scored EEG, not an independently scaled
    quantity.

    raw_trials : optional, a pre-loaded _reload_raw_eeg_trials(subject)
        result, to avoid re-reading raw EEG from disk when the caller already
        has it (e.g. inverting several arrays -- Y_true plus several models'
        Y_pred -- for the same subject). Reloaded internally when omitted.

    Note this is a linear transform: it restores physically interpretable
    units but does not change the relative amplitude gap between Y_pred and
    Y_true (that gap comes from prediction quality, i.e. r), so a weak model's
    prediction will still look small next to the actual signal in raw units.
    """
    if raw_trials is None:
        raw_trials = _reload_raw_eeg_trials(subject)
    if len(raw_trials) != len(trial_boundaries):
        raise ValueError(
            f"{subject}: reloaded {len(raw_trials)} raw trials but the "
            f"pickle has {len(trial_boundaries)} trial_boundaries -- raw EEG "
            f"on disk (or config.yaml) no longer matches what produced this "
            f"result. Can't safely invert z-scoring."
        )

    out = np.empty_like(Y)
    for (start, end), raw_t in zip(trial_boundaries, raw_trials):
        eeg = raw_t['eeg']
        if eeg.shape[0] != end - start:
            raise ValueError(
                f"{subject}: raw trial length {eeg.shape[0]} != pickled "
                f"trial length {end - start} for boundary ({start}, {end}). "
                f"Can't safely invert z-scoring."
            )
        mean, std = eeg.mean(axis=0), eeg.std(axis=0)
        out[start:end] = Y[start:end] * std + mean
    return out


def result_filename(save_dir, subject, model_family, feature_set, variant=None):
    model_tag = model_family if variant is None else f'{model_family}_{variant}'
    return save_dir / f'{subject}__{model_tag}__{feature_set}.pkl'


def per_trial_r(Y_true, Y_pred, trial_boundaries):
    """Per-trial, per-channel Pearson r. Returns (n_trials, n_channels)."""
    n_channels = Y_true.shape[1]
    out = np.zeros((len(trial_boundaries), n_channels))
    for ti, (start, end) in enumerate(trial_boundaries):
        for ch in range(n_channels):
            out[ti, ch] = pearsonr(Y_true[start:end, ch], Y_pred[start:end, ch])[0]
    return out


def build_result(*, subject, subject_type, feature_set, feature_keys, model_family,
                  channel_names, Y_true=None, Y_pred=None, trial_boundaries=None,
                  r_per_channel=None, model_variant=None, best_alpha=None,
                  alpha_selection=None, weights=None, training_history=None,
                  extra_meta=None):
    """Assemble the standardized result dict every script pickles.

    Usual case (sklearn/mne/conv)
    ------------------------------
    Y_true, Y_pred : (T_total, n_channels) ndarray
        Concatenated held-out predictions/actual, in trial order.
    trial_boundaries : list[(start, end)]
        Index ranges into Y_true/Y_pred per trial, so per-trial slices (for
        alignment plots, per-trial r, etc.) don't require re-running the model.
    r_per_channel is computed from Y_true/Y_pred automatically when both are given.

    Exception (eelbrain.boosting)
    ------------------------------
    eelbrain.boosting's cross-validated predictions aren't exposed as a plain,
    trial-aligned array (see EVALUATION_NOTES.md), so TRF_pickle_A_and_AM.py
    passes Y_true=Y_pred=None and supplies `r_per_channel` directly from
    `trf_cv.r`. In that case `per_trial_r` is left as None.

    Optional
    --------
    best_alpha, alpha_selection : ridge only.
        alpha_selection is a dict {alpha: mean_cv_r} from the LOOCV alpha
        search — previously computed then discarded without being saved.
    weights : (n_channels, n_lags, n_features) ndarray or None.
        The TRF kernel, where the model family has one in that shape (all
        ridge variants; conv 'linear'/'separable' variants, since their first
        conv layer *is* the TRF kernel).
    training_history : dict of per-epoch arrays, conv models only.
    """
    pt_r = None
    if Y_true is not None and Y_pred is not None:
        n_channels = Y_true.shape[1]
        computed_r = np.array([
            pearsonr(Y_true[:, c], Y_pred[:, c])[0] for c in range(n_channels)
        ])
        r_per_channel = computed_r if r_per_channel is None else r_per_channel
        if trial_boundaries is not None:
            pt_r = per_trial_r(Y_true, Y_pred, trial_boundaries)
    elif r_per_channel is None:
        raise ValueError(
            "build_result needs either (Y_true and Y_pred) or an explicit "
            "r_per_channel override.")

    # Cross-check channel labeling against the prediction array width, so a
    # mismatched channel list can't silently mislabel per-channel results.
    # Skipped when Y_true is None (the boosting-without-reconstruction case).
    if Y_true is not None and channel_names is not None:
        if len(channel_names) != Y_true.shape[1]:
            raise ValueError(
                f"channel_names length ({len(channel_names)}) != Y_true channel "
                f"count ({Y_true.shape[1]}) for {subject} / {feature_set} / "
                f"{model_family}."
            )

    meta = {
        'subject': subject,
        'subject_type': subject_type,
        'feature_set': feature_set,
        'feature_keys': list(feature_keys),
        'model_family': model_family,
        'model_variant': model_variant,
        'channel_names': list(channel_names),
        'trial_boundaries': trial_boundaries,
        'best_alpha': best_alpha,
        'date_run': str(date.today()),
    }
    if extra_meta:
        meta.update(extra_meta)

    # Correlations above are computed from the original (float64) arrays for
    # numerical accuracy; only the stored copies are downcast. A ~300MB/file
    # float64 Y_pred+Y_true pair (20 subjects x 2 feature_sets x ~6 models would
    # be 50-100+ GB) halves to ~150MB in float32, which is still far finer
    # than the 64 Hz EEG signal's actual precision.
    if Y_pred is not None:
        Y_pred = Y_pred.astype(np.float32)
    if Y_true is not None:
        Y_true = Y_true.astype(np.float32)

    return {
        'meta': meta,
        'r_per_channel': r_per_channel,
        'per_trial_r': pt_r,
        'Y_pred': Y_pred,
        'Y_true': Y_true,
        'weights': weights,
        'alpha_selection': alpha_selection,
        'training_history': training_history,
    }


def plot_alignment(result, save_dir, channel_idx=DEFAULT_CHANNEL_IDX, sfreq=DEFAULT_SFREQ,
                    raw_units=True):
    """Predicted-vs-actual EEG alignment plot, built entirely from a `result`
    dict (see build_result). Skipped when the result has no Y_true/Y_pred
    (the eelbrain.boosting exception, see build_result's docstring).

    raw_units : if True, invert the per-trial z-scoring (see
        _invert_zscore) so both traces are plotted in raw microvolts instead
        of z-score units. Requires the original raw EEG + config.yaml to
        still be reachable on disk (see _reload_raw_eeg_trials)."""
    Y_true, Y_pred = result['Y_true'], result['Y_pred']
    if Y_true is None or Y_pred is None:
        return

    meta = result['meta']
    subject, feature_set = meta['subject'], meta['feature_set']
    model_tag = meta['model_family']
    if meta.get('model_variant'):
        model_tag = f"{model_tag}_{meta['model_variant']}"

    if raw_units:
        trial_boundaries = meta['trial_boundaries']
        Y_true = _invert_zscore(Y_true, trial_boundaries, subject)
        Y_pred = _invert_zscore(Y_pred, trial_boundaries, subject)
        unit_label, actual_label = 'μV', 'Actual EEG (raw μV)'
    else:
        unit_label, actual_label = 'z-score', 'Actual EEG (z-scored)'

    r_vals = result['r_per_channel']
    ch = channel_idx if channel_idx < Y_true.shape[1] else 0
    n_plot = min(len(Y_true), int(10 * sfreq))
    t_plot = np.arange(n_plot) / sfreq

    fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
    fig.suptitle(
        f'Predicted vs Actual EEG  |  {subject}, channel {ch}\n'
        f'{model_tag}  ·  {feature_set}  ·  r = {r_vals[ch]:.3f}',
        fontsize=12, fontweight='bold')

    axes[0].plot(t_plot, Y_true[:n_plot, ch],
                 color='black', lw=0.7, label=actual_label)
    axes[0].plot(t_plot, Y_pred[:n_plot, ch],
                 color='seagreen', lw=0.9, alpha=0.85,
                 label=f'Predicted EEG  (r = {r_vals[ch]:.3f})')
    axes[0].set_ylabel(unit_label)
    axes[0].set_title(f'Actual vs Predicted EEG  ({model_tag})')
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(t_plot, Y_true[:n_plot, ch] - Y_pred[:n_plot, ch],
                 color='darkorange', lw=0.7, label='Residual (actual - predicted)')
    axes[1].axhline(0, color='black', lw=0.6, linestyle='--')
    axes[1].set_ylabel(unit_label)
    axes[1].set_xlabel('Time (s)')
    axes[1].set_title('Residual: Actual - Predicted')
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    suffix = '_raw' if raw_units else ''
    fname = save_dir / f"{subject}_{feature_set}_{model_tag}_alignment_ch{ch}{suffix}.png"
    plt.savefig(fname, dpi=150, bbox_inches='tight')
    plt.close(fig)
    return fname


def plot_alignment_rescaled(result, save_dir, channel_idx=DEFAULT_CHANNEL_IDX, sfreq=DEFAULT_SFREQ,
                             raw_units=True, n_seconds=0.7):
    """Predicted-vs-actual EEG alignment plot, like `plot_alignment`, but with
    the predicted trace rescaled to match the actual trace's amplitude
    (std-matching gain applied to Y_pred only) before plotting.

    Why this exists (see paper §4.4 / Figure 4): predicted EEG amplitude
    shrinks toward the (z-scored) mean of ~0 relative to the actual trace even
    when the predicted *shape*/timing tracks it well -- expected for a
    regularized/CV'd model with r well below 1, but it makes the predicted
    curve read as a flat line near zero in a plain overlay. Rescaling display
    amplitude only, and stating that plainly in the title/caption, keeps this
    from being mistaken for a higher correlation than what `r` (computed from
    the *original*, unscaled Y_pred -- rescaling for display never touches
    r_per_channel) actually reports.

    Gain is a single scalar per (subject, channel): std(Y_true) / std(Y_pred)
    over the plotted window, so the predicted trace's *curvature* becomes
    visible without altering its timing or sign.
    """
    Y_true, Y_pred = result['Y_true'], result['Y_pred']
    if Y_true is None or Y_pred is None:
        return

    meta = result['meta']
    subject, feature_set = meta['subject'], meta['feature_set']
    model_tag = meta['model_family']
    if meta.get('model_variant'):
        model_tag = f"{model_tag}_{meta['model_variant']}"

    if raw_units:
        trial_boundaries = meta['trial_boundaries']
        Y_true = _invert_zscore(Y_true, trial_boundaries, subject)
        Y_pred = _invert_zscore(Y_pred, trial_boundaries, subject)
        unit_label = 'μV'
    else:
        unit_label = 'z-score'

    r_vals = result['r_per_channel']
    ch = channel_idx if channel_idx < Y_true.shape[1] else 0
    n_plot = min(len(Y_true), int(n_seconds * sfreq))
    t_plot = np.arange(n_plot) / sfreq

    true_plot = Y_true[:n_plot, ch]
    pred_plot = Y_pred[:n_plot, ch]
    pred_std = pred_plot.std()
    gain = true_plot.std() / pred_std if pred_std > 0 else 1.0
    pred_rescaled = pred_plot * gain

    fig, ax = plt.subplots(figsize=(14, 4))
    # fig.suptitle(
    #     f'Predicted vs Actual EEG (predicted trace rescaled ×{gain:.1f} for visibility)\n'
    #     f'{subject}, channel {ch}  ·  {model_tag}  ·  {feature_set}  ·  r = {r_vals[ch]:.3f}',
    #     fontsize=12, fontweight='bold')
    ax.plot(t_plot, true_plot, color='black', lw=0.8, label='Actual EEG')
    ax.plot(t_plot, pred_rescaled, color='seagreen', lw=1.0, alpha=0.85,
            label=f'Predicted EEG ×{gain:.1f}')
    ax.set_ylabel(unit_label)
    ax.set_xlabel('Time (s)')
    ax.legend(fontsize=13)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    suffix = '_raw' if raw_units else ''
    fname = save_dir / f"{subject}_{feature_set}_{model_tag}_alignment_ch{ch}{suffix}_rescaled.png"
    plt.savefig(fname, dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    print(
        f'Predicted vs Actual EEG (predicted trace rescaled ×{gain:.1f} for visibility)\n'
        f'{subject}, channel {ch}  ·  {model_tag}  ·  {feature_set}  ·  r = {r_vals[ch]:.3f}'
        )
    return fname


def _build_sensor(channel_names):
    """eelbrain.Sensor reconstructed from channel *names* alone (the pickle
    schema doesn't save positions/montage) by matching against a short list
    of candidate standard montages. Raises if none of them cover every name
    in `channel_names` -- add the dataset's real montage to
    _CANDIDATE_MONTAGES rather than silently guessing."""
    errors = []
    for montage in _CANDIDATE_MONTAGES:
        try:
            return eelbrain.Sensor.from_montage(montage, channels=channel_names)
        except ValueError as e:
            errors.append(f"{montage}: {e}")
    raise ValueError(
        f"None of the candidate montages {_CANDIDATE_MONTAGES} contain all "
        f"channel names {channel_names}. Add the correct montage to "
        f"_CANDIDATE_MONTAGES in results.py. Errors: {errors}"
    )


def _build_weight_ndvars(result, tmin=DEFAULT_TMIN, tmax=DEFAULT_TMAX, sfreq=DEFAULT_SFREQ):
    """List of (sensor, time) NDVars, one per predictor in
    result['meta']['feature_keys'], built from result['weights'] -- the TRF
    kernel (see build_result's docstring). Returns None if this result has no
    weights (e.g. conv 'nonlinear').

    result['weights'] comes in two shapes depending on model family (see
    TRF_mne.py / TRF_sklearn.py / TRF_conv.py / TRF_boosting.py):

    - ridge (sklearn_ridge, mne_ridge) / conv 'linear'/'separable': a single
      (n_channels, n_lags, n_features) ndarray, feature axis in
      meta['feature_keys'] order. The lag axis isn't saved in meta, so it's
      rebuilt from tmin/tmax/sfreq -- these must match the window the model
      was actually fit with (config.yaml's trf.tmin/trf.tmax/
      preprocessing.sfreq), which is what DEFAULT_TMIN/DEFAULT_TMAX/
      DEFAULT_SFREQ already encode by project convention (see module-level
      comment above).
    - boosting: a dict {'predictor_order', 'h_by_predictor': {name: (n_time,
      n_sensor) ndarray}, 'h_time': array} (TRF_boosting.extract_weights).
      Its own explicit h_time array is used for the time axis instead of
      tmin/tmax/sfreq, since it reflects the actual boosting basis/window.
    """
    weights = result['weights']
    if weights is None:
        return None
    meta = result['meta']
    sensor = _build_sensor(meta['channel_names'])

    if isinstance(weights, dict):  # boosting
        h_time = np.asarray(weights['h_time'])
        time_axis = eelbrain.UTS(h_time[0], h_time[1] - h_time[0], len(h_time))
        return [
            eelbrain.NDVar(weights['h_by_predictor'][name].T, (sensor, time_axis), name=name)
            for name in weights['predictor_order']
        ]

    n_lags = weights.shape[1]
    time_axis = eelbrain.UTS(tmin, 1 / sfreq, n_lags)
    return [
        eelbrain.NDVar(weights[:, :, i], (sensor, time_axis), name=key)
        for i, key in enumerate(meta['feature_keys'])
    ]


def _model_title_tag(meta):
    model_tag = meta['model_family']
    if meta.get('model_variant'):
        model_tag = f"{model_tag}_{meta['model_variant']}"
    return model_tag


def _render_weights_array(ndvars, fname, title, channels=None, show_scalps=True,
                           tmin=DEFAULT_TMIN, tmax=DEFAULT_TMAX):
    """Shared TopoArray/Array rendering, used both for a single subject's
    weights (_plot_topoarray_weights) and for a grand average across
    subjects (plot_topoarray) -- the NDVars are (sensor, time) either way,
    so the same rendering code applies unchanged.

    show_scalps : if False, skip the scalp topomap panels and plot only the
        channel-by-lag raster (eelbrain.plot.Array instead of TopoArray).
        Also lets `channels` go below 4 entries, since eelbrain's topomap
        needs at least 4 sensor positions to fit the scalp sphere -- Array
        has no such requirement.
    """
    if channels is not None:
        ndvars = [nd.sub(sensor=channels) for nd in ndvars]
    if show_scalps:
        times = [tmin + f * (tmax - tmin) for f in _TOPOARRAY_TIME_FRACTIONS]
        p = eelbrain.plot.TopoArray(
            ndvars, t=times, xlim=(tmin, tmax), w=12, h=6, clip='circle',
            show=False, title=title)
    else:
        p = eelbrain.plot.Array(ndvars, xlim=(tmin, tmax), w=12, h=6, show=False, title=title)
    p.save(fname)
    p.close()
    return fname


def _render_weights_butterfly(ndvars, fname, title, channels=None,
                               tmin=DEFAULT_TMIN, tmax=DEFAULT_TMAX):
    """Shared TopoButterfly rendering -- see _render_weights_array."""
    if channels is not None:
        ndvars = [nd.sub(sensor=channels) for nd in ndvars]
    p = eelbrain.plot.TopoButterfly(
        ndvars,
        xlim=(tmin, tmax),
        w=12,
        h=6,
        clip='circle',
        show=False,
        title=title,
        xticklabels='bottom',
        yticklabels='bottom',
        )
    p.save(fname)
    p.close()
    return fname


def _plot_topoarray_weights(result, save_dir, channels=None, show_scalps=True,
                             tmin=DEFAULT_TMIN, tmax=DEFAULT_TMAX, sfreq=DEFAULT_SFREQ):
    """TRF weights as an eelbrain TopoArray (or, with show_scalps=False, a
    scalp-map-free eelbrain Array), one overlaid NDVar per predictor, for a
    single already-loaded `result` dict -- see plot_topoarray for the
    multi-model, multi-subject grand-average, load-from-disk wrapper.

    channels : optional list of channel names to restrict the plot to (e.g.
        3 channels of interest), via NDVar.sub(sensor=channels).
    """
    ndvars = _build_weight_ndvars(result, tmin=tmin, tmax=tmax, sfreq=sfreq)
    if ndvars is None:
        return None

    meta = result['meta']
    subject, feature_set = meta['subject'], meta['feature_set']
    model_tag = _model_title_tag(meta)

    title = f'{subject}  ·  {model_tag}  ·  {feature_set}  ·  TRF weights'
    suffix = '' if show_scalps else '_noscalp'
    fname = save_dir / f"{subject}_{feature_set}_{model_tag}_topoarray_weights{suffix}.png"
    return _render_weights_array(ndvars, fname, title, channels=channels,
                                  show_scalps=show_scalps, tmin=tmin, tmax=tmax)


def _plot_topobutterfly_weights(result, save_dir, channels=None, tmin=DEFAULT_TMIN,
                                 tmax=DEFAULT_TMAX, sfreq=DEFAULT_SFREQ):
    """TRF weights as an eelbrain TopoButterfly, one overlaid NDVar per
    predictor, for a single already-loaded `result` dict -- see
    plot_topobutterfly for the multi-model, multi-subject grand-average,
    load-from-disk wrapper.

    channels : optional list of channel names to restrict the plot to (e.g.
        3 channels of interest), via NDVar.sub(sensor=channels).
    """
    ndvars = _build_weight_ndvars(result, tmin=tmin, tmax=tmax, sfreq=sfreq)
    if ndvars is None:
        return None

    meta = result['meta']
    subject, feature_set = meta['subject'], meta['feature_set']
    model_tag = _model_title_tag(meta)

    title = f'{subject}  ·  {model_tag}  ·  {feature_set}  ·  TRF weights'
    fname = save_dir / f"{subject}_{feature_set}_{model_tag}_topobutterfly_weights.png"
    return _render_weights_butterfly(ndvars, fname, title, channels=channels, tmin=tmin, tmax=tmax)


def _load_model_result(model, subject, feature_set, pickle_folder):
    """Load one model's result pickle -- same filename convention as
    analyze_results.load_result, duplicated here (rather than imported) so
    results.py stays free of any dependency on analyze_results.py, keeping
    the import direction one-way (analyze_results.py imports results.py,
    never the reverse).
    """
    sub_str = subject if isinstance(subject, str) else f"Sub{subject}"
    return eelbrain.load.unpickle(
        f"results/{pickle_folder}/{sub_str}__{model}__{feature_set}.pkl")


def _default_subjects():
    """Every subject in config.yaml's subject list (currently Sub1..Sub20),
    used as the default grand-average population for plot_topoarray /
    plot_topobutterfly. Lazy import to avoid a hard config.yaml dependency
    for callers who always pass `subjects` explicitly -- same pattern as
    _reload_raw_eeg_trials's lazy `from config import load_config`."""
    from config import load_config
    return list(load_config().subjects)


def _average_weight_ndvars(model, subjects, feature_set, pickle_folder, tmin, tmax, sfreq):
    """Grand-average (sensor, time) NDVars, one per predictor, for one model
    -- averaged across `subjects` only. Each subject's per-predictor
    (sensor, time) NDVar (from _build_weight_ndvars) is stacked along a new
    Case=subject dimension (eelbrain.combine) and reduced with .mean('case');
    the sensor and time dimensions themselves are never touched, so
    per-channel, per-lag resolution is preserved exactly -- this is an
    average *across subjects*, not across channels or time.

    Subjects with no saved pickle, or no weights for this model (e.g. conv
    'nonlinear'), are skipped. Raises ValueError if the predictor names
    disagree across the subjects that were loaded (would indicate a
    feature_set/config mismatch between subjects' saved runs).

    Returns (ndvars, n_subjects_used), or (None, 0) if no subject in
    `subjects` had usable weights for this model.
    """
    per_predictor = None
    predictor_names = None
    for subject in subjects:
        try:
            result = _load_model_result(model, subject, feature_set, pickle_folder)
        except FileNotFoundError:
            continue
        ndvars = _build_weight_ndvars(result, tmin=tmin, tmax=tmax, sfreq=sfreq)
        if ndvars is None:
            continue
        names = [nd.name for nd in ndvars]
        if predictor_names is None:
            predictor_names = names
            per_predictor = {name: [] for name in names}
        elif names != predictor_names:
            raise ValueError(
                f"{subject}/{model}: predictor order {names} doesn't match "
                f"{predictor_names} from earlier subjects -- feature_set/config "
                f"mismatch across subjects?"
            )
        for name, nd in zip(names, ndvars):
            per_predictor[name].append(nd)

    if predictor_names is None:
        return None, 0

    n = len(per_predictor[predictor_names[0]])
    averaged = []
    for name in predictor_names:
        mean_nd = eelbrain.combine(per_predictor[name]).mean('case')
        mean_nd.name = name
        averaged.append(mean_nd)
    return averaged, n


def plot_topoarray(save_dir, subjects=None, models=DEFAULT_TRF_MODELS, feature_set='acoustic',
                    channels=None, show_scalps=True, pickle_folder='baselines',
                    tmin=DEFAULT_TMIN, tmax=DEFAULT_TMAX, sfreq=DEFAULT_SFREQ):
    """One eelbrain TopoArray PNG per model in `models`, each showing that
    model's grand-average TRF weights (one overlaid curve per predictor in
    `feature_set`) across the tmin..tmax lag window, averaged across
    `subjects`. Averaging is only over subjects -- channel and lag-time
    resolution are untouched (see _average_weight_ndvars), so the plot still
    shows per-channel, per-lag detail. Loads each (model, subject)'s saved
    result pickle from
    `results/{pickle_folder}/{subject}__{model}__{feature_set}.pkl`.

    subjects : a single subject (str/int) or a list of subjects to average
        over. Defaults to every subject in config.yaml (grand average,
        currently n=20, Sub1..Sub20) -- pass a single subject (or a 1-item
        list) to get that one subject's own weights, as before.
    channels : optional list of channel names to restrict every plot to.
    show_scalps : if False, plot a channel-by-lag raster only (no scalp
        topomap panels, eelbrain.plot.Array instead of TopoArray) -- also
        lifts the >=4-channel requirement that TopoArray's topomaps need, so
        `channels` can be fewer than 4 names.

    Returns {model: fname} for models that had weights saved for at least
    one subject; models with no weights at all (e.g. conv 'nonlinear') are
    skipped.
    """
    if subjects is None:
        subjects = _default_subjects()
    elif isinstance(subjects, (str, int)):
        subjects = [subjects]

    fnames = {}
    for model in models:
        ndvars, n = _average_weight_ndvars(model, subjects, feature_set, pickle_folder,
                                            tmin, tmax, sfreq)
        if ndvars is None:
            continue
        title = f'Grand average (n={n})  ·  {model}  ·  {feature_set}  ·  TRF weights'
        suffix = '' if show_scalps else '_noscalp'
        fname = save_dir / f"grand_average_n{n}_{feature_set}_{model}_topoarray_weights{suffix}.png"
        fnames[model] = _render_weights_array(ndvars, fname, title, channels=channels,
                                               show_scalps=show_scalps, tmin=tmin, tmax=tmax)
    return fnames


def plot_topobutterfly(save_dir, subjects=None, models=DEFAULT_TRF_MODELS, feature_set='acoustic',
                        channels=None, pickle_folder='baselines', tmin=DEFAULT_TMIN,
                        tmax=DEFAULT_TMAX, sfreq=DEFAULT_SFREQ):
    """One eelbrain TopoButterfly PNG per model in `models`, each showing
    that model's grand-average TRF weights (one overlaid curve per predictor
    in `feature_set`) across the tmin..tmax lag window, averaged across
    `subjects`. See plot_topoarray for the averaging rule (subjects only,
    channels/lags untouched) and the `subjects`/`channels` argument shapes.

    Returns {model: fname} for models that had weights saved for at least
    one subject; models with no weights at all (e.g. conv 'nonlinear') are
    skipped.
    """
    if subjects is None:
        subjects = _default_subjects()
    elif isinstance(subjects, (str, int)):
        subjects = [subjects]

    fnames = {}
    for model in models:
        ndvars, n = _average_weight_ndvars(model, subjects, feature_set, pickle_folder,
                                            tmin, tmax, sfreq)
        if ndvars is None:
            continue
        title = f'Grand average (n={n})  ·  {model}  ·  {feature_set}  ·  TRF weights'
        fname = save_dir / f"grand_average_n{n}_{feature_set}_{model}_topobutterfly_weights.png"
        fnames[model] = _render_weights_butterfly(ndvars, fname, title, channels=channels,
                                                   tmin=tmin, tmax=tmax)
    return fnames



def _contrast_cmap(cmap, gamma, n=512):
    """Resample `cmap` so the value -> colour mapping is steep around the
    middle of its range and flat towards the ends, without changing the range
    itself.

    eelbrain maps a value linearly onto [0, 1] and looks the colormap up
    there, and exposes no `norm` argument to change that -- so the warp is
    baked into the colormap instead of the normalization: the returned
    colormap is `cmap` re-sampled at warped positions, which produces exactly
    the same picture a non-linear norm would.

    The warp is a signed power law about the midpoint,
    ``u -> 0.5 * (1 + sign(d) * |d| ** gamma)`` for ``d = 2u - 1``, so

    - it is symmetric about the midpoint: zero still maps to the colormap's
      middle colour, and +x and -x stay equidistant from it;
    - it is monotonic, so a colormap that was monotonic in lightness (the
      point of _TOPOARRAY_MODELS_CMAP) still is, and the greyscale print still
      reads dark = trough, light = peak;
    - `gamma` < 1 expands the middle and compresses the ends -- what a
      distribution piled up at zero needs. `gamma` = 1 is a no-op, and > 1
      would do the opposite.

    The cost is that the colour scale is no longer proportional to the value:
    differences near zero are exaggerated relative to differences near vmax,
    which is why the colorbar built from this is deliberately labeled by sign
    rather than by number.
    """
    base = matplotlib.colormaps[cmap] if isinstance(cmap, str) else cmap
    if gamma == 1:
        return base
    d = np.linspace(-1, 1, n)
    warped = 0.5 * (1 + np.sign(d) * np.abs(d) ** gamma)
    return matplotlib.colors.ListedColormap(
        base(warped), name=f'{base.name}_contrast{gamma:g}')


def plot_topoarray_models(save_dir, subjects=None, models=DEFAULT_TRF_MODELS, feature_set='acoustic',
                           channels=None, pickle_folder='baselines', normalize=True,
                           show_scalps=True, topo_time=DEFAULT_TOPO_TIME,
                           cmap=_TOPOARRAY_MODELS_CMAP, contrast=_TOPOARRAY_MODELS_CONTRAST,
                           contour_levels=_TOPOARRAY_MODELS_CONTOUR_LEVELS, colorbar=True,
                           tmin=DEFAULT_TMIN, tmax=DEFAULT_TMAX, sfreq=DEFAULT_SFREQ):
    """Single eelbrain-rendered figure comparing every model in `models`,
    grouped by predictor -- one *column* per predictor in `feature_set`
    (e.g. "Envelope" then "Onset" for the default acoustic feature set),
    each column one row per model in `models` order. E.g. with the defaults
    this reads left to right: an "Envelope" column (Boosting, Ridge, Linear
    CNN rows), then an "Onset" column (same rows), so every model can be
    compared directly within a predictor (down a column) and every predictor
    within a model (across a row).

    Each row is a channel-by-time `eelbrain.plot.Array` raster --
    Array needs >=2 sensors to draw that image, so unlike a single-channel
    NDVar this can't collapse further; pass `channels` (e.g.
    `['Fz', 'Cz', 'Pz', 'T7', 'T8']`) to keep each row to a legible handful of
    sensors rather than the full 64. Each predictor's column is its own Array
    figure -- rendered with identical row heights, top/bottom margins and
    figure height so their rows line up -- pasted side by side into one PNG
    with a hairline gap between columns; each column draws its own x-axis
    ticks/label, with the predictor name as a heading above it.

    Only the leftmost column is labeled: the model name is drawn once per
    row, rotated, at the far left of the whole figure (not as an axtitle
    over every axis of every column), and the sensor tick labels appear
    there only, thinned to _TOPOARRAY_MODELS_MAX_YTICKS so a 64-channel
    raster doesn't stack them on top of each other. Every column plots the
    same models in the same order on the same sensors, so repeating either
    per column would only push the columns apart. Array's default per-axis
    "Sensor" y-label is suppressed throughout.

    The figure is sized for one column of a two-column paper: small axes
    (_TOPOARRAY_MODELS_AXW/AXH) against large type, rendered at
    _TOPOARRAY_MODELS_DPI so it stays sharp when scaled down to ~3.4in. The
    axes are small *relative to the fonts* on purpose -- widening them
    without scaling the fonts up to match is what makes this kind of figure
    illegible in print.

    show_scalps : if True (default), draw a scalp topomap next to each
        raster, showing that model/predictor's whole-head weight
        distribution at `topo_time`; the lag it is taken from is marked on
        the raster with a dotted vertical line. The topomaps always use the
        *full* sensor set, never `channels` -- the raster shows a few
        channels over all lags, the topomap all channels at one lag -- which
        also sidesteps eelbrain's >=4-sensor requirement for fitting a scalp
        sphere (so `channels` may still be fewer than 4 names). Pass False
        for rasters only, as this function did before.
    topo_time : the time lag (in seconds, same axis as tmin/tmax) the scalp
        topomaps are taken at; default DEFAULT_TOPO_TIME (0.2 s, i.e.
        T+200 ms). Ignored when show_scalps=False. Raises ValueError if it
        falls outside the plotted lag window.

    normalize : if True (default), each model's weights are divided by that
        model's own max absolute value (across both its predictors and every
        plotted channel) before plotting, so every model's row uses a
        comparable color range regardless of that model's raw weight scale
        (e.g. an impulse-response-derived kernel for a nonlinear model can be
        orders of magnitude larger than a ridge kernel, which would otherwise
        wash out every other row's color scale -- eelbrain.plot.Array shares
        one vmax across all rows passed to it in one call). This is a per-
        model scalar rescale only -- it does not touch relative amplitude
        *within* a model's own two predictors, or the shape/timing of any
        row's peaks and troughs -- so cross-model comparisons here are about
        relative *pattern*, not absolute weight magnitude. Pass False to plot
        raw weights.

    Color scales: one vmax, computed across every model and predictor, is
    shared by all the rasters, so the side-by-side columns are directly
    comparable (each column would otherwise get its own vmax from its own
    Array call). The topomaps share a second vmax of their own, computed the
    same way over the full sensor set -- identical to the raster vmax when
    `channels` is None, and larger when `channels` restricts the rasters to a
    subset that excludes the strongest sensors. Both are symmetric (-vmax,
    +vmax), so the colorbar's sign is valid for rasters and topomaps alike
    even when their magnitudes differ.

    Black-and-white printing: this figure has to stay readable once a printer
    converts it to greyscale, which is what drives its three colour choices.

    cmap : colormap for both the rasters and the topomaps; default
        _TOPOARRAY_MODELS_CMAP ('xpolar', eelbrain's red/white/blue). Being
        diverging, it is symmetric in lightness about zero, so +w and -w print
        as the same mid-grey: in a black-and-white copy peaks and troughs
        cannot be told apart by tone, only by the dashed-vs-solid contour
        outlines. Pass a colormap that is monotonic in lightness ('magma',
        'cividis', 'inferno') for a version that survives greyscale
        everywhere; see _TOPOARRAY_MODELS_CMAP for the full trade-off.
    contrast : exponent warping `cmap`'s value -> colour ramp about zero;
        default _TOPOARRAY_MODELS_CONTRAST (1.0, i.e. a plain linear ramp and
        a no-op). Below 1 the ramp moves quickly either side of zero and
        saturates towards +/-vmax, which is what a colormap with a mid-tone
        centre needs given how concentrated at zero these weights are (half of
        all plotted cells sit within |0.07| of vmax). The default 'xpolar'
        already steepens near zero itself, so it wants no extra warp -- 0.75
        adds a little more separation, and anything much lower saturates the
        figure. See _contrast_cmap for the warp and what it preserves: zero
        stays at the midpoint and the ramp stays monotonic, so it never
        changes which colour means which sign. It does make the colour scale
        non-proportional to the value, which is part of why the colorbar is
        labeled by sign rather than by number.
    contour_levels : iso-levels (in units of vmax, so -1..1) drawn as thin
        black lines over every raster and topomap; default
        _TOPOARRAY_MODELS_CONTOUR_LEVELS ((-0.5, 0.5)), i.e. an outline around
        everything at least half the shared vmax. That is a magnitude cue that
        survives greyscale and any colormap, and it is what makes the strong
        blobs pop out of a raster whose background is now a mid-tone rather
        than white. 0 is intentionally not a default level: most of each
        raster sits near zero, so a zero contour traces every noise sign-flip.
        Pass None or () for no contours.
    colorbar : if True (default), a single horizontal colorbar is rendered and
        pasted under the columns, ticked at -vmax / 0 / +vmax and labeled
        'Trough' / '0' / 'Peak', so the direction of the ramp can be read off
        the figure itself rather than inferred from the colours.

    subjects, pickle_folder, tmin, tmax, sfreq : see plot_topoarray -- same
    grand-average-across-subjects rule (_average_weight_ndvars): averaging is
    only over subjects, so the lag-time resolution plotted here is untouched.
    channels : optional list of channel names to restrict every raster to
        (see above); None plots every channel in the data.

    Returns the saved PNG path. Raises ValueError if none of `models` had any
    grand-average weights for `feature_set`.
    """
    from PIL import Image, ImageChops

    if subjects is None:
        subjects = _default_subjects()
    elif isinstance(subjects, (str, int)):
        subjects = [subjects]

    per_model = {}       # model -> {predictor: NDVar}, restricted to `channels`
    per_model_full = {}  # model -> {predictor: NDVar}, every sensor (topomaps)
    n_used = {}
    for model in models:
        ndvars, n = _average_weight_ndvars(model, subjects, feature_set, pickle_folder,
                                            tmin, tmax, sfreq)
        if ndvars is None:
            continue
        full_ndvars = ndvars
        if channels is not None:
            ndvars = [nd.sub(sensor=channels) for nd in ndvars]
        if normalize:
            # Scale from the *plotted* channels (as before), applied to the
            # full-sensor copies too so a model's raster and its topomaps
            # stay on one scale.
            scale = max(np.abs(nd.x).max() for nd in ndvars)
            if scale > 0:
                ndvars = [nd / scale for nd in ndvars]
                full_ndvars = [nd / scale for nd in full_ndvars]
        per_model[model] = {nd.name: nd for nd in ndvars}
        per_model_full[model] = {nd.name: nd for nd in full_ndvars}
        n_used[model] = n

    if not per_model:
        raise ValueError(f"No grand-average weights found for any of {models} / {feature_set}")

    predictor_names = list(next(iter(per_model.values())).keys())
    axtitles = [f"{MODEL_DISPLAY_NAMES.get(m, m)}" for m in per_model]

    # One vmax across every model/predictor so the columns share a color
    # scale; a second one over the full sensor set for the topomaps.
    vmax = max(np.abs(nd.x).max() for row in per_model.values() for nd in row.values())
    vmax_topo = max(np.abs(nd.x).max() for row in per_model_full.values() for nd in row.values())

    # Contour levels arrive as fractions of vmax so the same setting works
    # whether or not `normalize` is on; the rasters and the topomaps have
    # different vmaxes, so each scales the fractions by its own.
    def _contours(scale):
        if not contour_levels:
            return None
        return {'levels': sorted(lvl * scale for lvl in contour_levels),
                'colors': 'black', 'linewidths': 0.6, 'alpha': 0.55}

    raster_contours = _contours(vmax)
    topo_contours = _contours(vmax_topo)

    # Warped once here and passed everywhere below (rasters, topomaps and the
    # colorbar), so all three stay on exactly the same value -> colour mapping.
    plot_cmap = _contrast_cmap(cmap, contrast)

    # vmin is passed explicitly everywhere below. `cmap` is a *sequential*
    # colormap (that is what makes it survive greyscale), and eelbrain only
    # infers a symmetric -vmax..vmax range for the diverging maps it knows --
    # left to itself it would anchor at vmin=0 and flatten every negative
    # weight onto the dark end of the ramp.

    if show_scalps:
        time_dim = next(iter(next(iter(per_model_full.values())).values())).time
        if not (time_dim.tmin <= topo_time <= time_dim.tstop):
            raise ValueError(
                f"topo_time={topo_time} is outside the plotted lag window "
                f"({time_dim.tmin} .. {time_dim.tstop} s)")

    block_paths = []
    block_images = []
    n_blocks = len(predictor_names)
    # Sized for a single column of a two-column paper: the figure below is
    # rendered at roughly 2x that column width, with correspondingly large
    # fonts, so that scaling the PNG down to ~3.4in still leaves ~8pt text.
    # Keeping the axes small relative to the type is the whole point -- don't
    # widen axw/axh without scaling the fonts with them.
    font_rc = {'font.size': 17, 'axes.titlesize': 17, 'axes.labelsize': 17,
               'xtick.labelsize': 16, 'ytick.labelsize': 16}
    with matplotlib.rc_context(font_rc):
        for bi, predictor in enumerate(predictor_names):
            is_first = bi == 0
            block_label = _PREDICTOR_DISPLAY_NAMES.get(predictor, predictor.title())
            block_ndvars = [per_model[model][predictor] for model in per_model]
            # Only the leftmost column carries the row (model) labels and the
            # sensor tick labels -- every column plots the same models in the
            # same order on the same sensors, so repeating them per column
            # only pushes the columns apart. That lets every later column run
            # with a hairline left margin, which is what keeps the gap
            # between columns small.
            # The right margin reserves the strip the topomaps are drawn into
            # (one square per row, slightly smaller than the row) -- see below.
            topo_w = 0.8 * _TOPOARRAY_MODELS_AXH if show_scalps else 0.0
            margins = {'left': 0.95 if is_first else 0.1,
                       'right': (topo_w + 0.2) if show_scalps else 0.35,
                       'top': 0.5, 'bottom': 0.8, 'wspace': 0.1, 'hspace': 0.3}
            p = eelbrain.plot.Array(
                block_ndvars, axtitle=False, ylabel=False, vmax=vmax, vmin=-vmax,
                cmap=plot_cmap, contours=raster_contours,
                columns=1, axh=_TOPOARRAY_MODELS_AXH, axw=_TOPOARRAY_MODELS_AXW,
                xlim=(tmin, tmax), xticklabels='bottom', xlabel=True,
                yticklabels='left' if is_first else 'none',
                margins=margins, show=False)
            fig_w, fig_h = p.figure.get_size_inches()

            # The rasters are too narrow for eelbrain's default tick density
            # at this font size; 4 bins keeps the labels from colliding.
            for ax in p.axes:
                ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=4))

            # Same on the sensor axis, which eelbrain labels densely enough
            # that a full 64-channel raster (`channels=None`) would stack its
            # names on top of each other in a row this short. Needs a draw
            # first, since the tick text isn't populated until then.
            if is_first:
                p.figure.canvas.draw()
                for ax in p.axes:
                    ticks = ax.get_yticks()
                    step = int(np.ceil(len(ticks) / _TOPOARRAY_MODELS_MAX_YTICKS))
                    if step > 1:
                        labels = [t.get_text() for t in ax.get_yticklabels()]
                        ax.set_yticks(ticks[::step], labels[::step])

            if show_scalps:
                for ax, model in zip(p.axes, per_model):
                    # Black: with a white-at-zero diverging colormap most of
                    # the raster is pale, so a white marker would vanish into
                    # it. (A monotonically-light colormap needs the opposite --
                    # see the `cmap` note in the docstring.)
                    ax.axvline(topo_time, color='k', linestyle=':', linewidth=1.2)
                    pos = ax.get_position()
                    # Square in display units: the figure is wider than it is
                    # tall, so the width fraction is scaled by fig_h/fig_w.
                    h = pos.height * topo_w / _TOPOARRAY_MODELS_AXH
                    topo_ax = p.figure.add_axes([
                        pos.x1 + 0.1 / fig_w, pos.y0 + (pos.height - h) / 2,
                        h * fig_h / fig_w, h])
                    eelbrain.plot.Topomap(
                        per_model_full[model][predictor].sub(time=topo_time),
                        axes=topo_ax, vmax=vmax_topo, vmin=-vmax_topo, clip='circle',
                        cmap=plot_cmap, contours=topo_contours,
                        axtitle=False, show=False)

            # One model label per row, at the far left of the whole figure
            # (the leftmost column's left margin), instead of a title over
            # every axis in every column.
            if is_first:
                for ax, model in zip(p.axes, per_model):
                    pos = ax.get_position()
                    p.figure.text(0.24 / fig_w, (pos.y0 + pos.y1) / 2,
                                  MODEL_DISPLAY_NAMES.get(model, model),
                                  rotation=90, ha='center', va='center',
                                  fontsize=17)

            pos_top = p.axes[0].get_position()
            p.figure.text((pos_top.x0 + pos_top.x1) / 2, pos_top.y1 + 0.08 / fig_h,
                          block_label, ha='center', va='bottom', fontsize=18)
            block_path = save_dir / f"_topoarray_models_block_{predictor}.png"
            p.save(block_path, dpi=_TOPOARRAY_MODELS_DPI)
            p.close()
            block_paths.append(block_path)
            block_images.append(Image.open(block_path))

    gap_px = round(0.04 * _TOPOARRAY_MODELS_DPI)
    height = max(im.height for im in block_images)
    total_width = sum(im.width for im in block_images) + gap_px * (n_blocks - 1)

    # One shared colorbar under the columns, so which end of the ramp is a
    # peak and which a trough can be read off the figure rather than inferred
    # from the colours -- the whole point of the greyscale-safe colormap above
    # is lost if the reader has to know 'dark = negative' from the caption.
    # Rendered as its own small figure and pasted in, since the columns are
    # already separate eelbrain figures composited with PIL.
    cbar_image = None
    if colorbar:
        cbar_w_in = _TOPOARRAY_MODELS_CBAR_W_FRAC * total_width / _TOPOARRAY_MODELS_DPI
        # Words rather than numbers: with `normalize` on, the numbers are in
        # arbitrary per-model units and the rasters' vmax differs from the
        # topomaps' anyway -- but both are symmetric about 0, so the *sign*
        # this labels is correct for every panel in the figure.
        cbar_ticks = {-vmax: 'Trough\n(\u2212)', 0.0: '0', vmax: 'Peak\n(+)'}
        cbar_label = 'TRF weight (normalized)' if normalize else 'TRF weight'
        with matplotlib.rc_context(font_rc):
            cb = eelbrain.plot.ColorBar(
                plot_cmap, vmin=-vmax, vmax=vmax, ticks=cbar_ticks,
                orientation='horizontal', w=cbar_w_in, h=_TOPOARRAY_MODELS_CBAR_H,
                show=False)
            cbar_path = save_dir / "_topoarray_models_colorbar.png"
            cb.save(cbar_path, dpi=_TOPOARRAY_MODELS_DPI)
            cb.close()
        block_paths.append(cbar_path)
        cbar_image = Image.open(cbar_path)
        # eelbrain sizes the ColorBar figure to `h` and centres the bar in it,
        # which leaves a thick white band above the bar; trimmed off so the
        # colorbar sits under the columns rather than floating below them.
        bbox = ImageChops.difference(
            cbar_image.convert('RGB'),
            Image.new('RGB', cbar_image.size, 'white')).getbbox()
        if bbox is not None:
            cbar_image = cbar_image.crop(bbox)
        height += cbar_image.height + gap_px

    combined = Image.new('RGB', (total_width, height), 'white')
    x = 0
    row_h = 0
    for im in block_images:
        combined.paste(im, (x, 0))
        x += im.width + gap_px
        row_h = max(row_h, im.height)
        im.close()
    if cbar_image is not None:
        combined.paste(cbar_image, ((total_width - cbar_image.width) // 2, row_h + gap_px))
        cbar_image.close()

    fname = save_dir / f"grand_average_{feature_set}_topoarray_models.png"
    combined.save(fname)
    for block_path in block_paths:
        block_path.unlink(missing_ok=True)

    return fname


def save_result(path, result, channel_idx=DEFAULT_CHANNEL_IDX, sfreq=DEFAULT_SFREQ):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'wb') as f:
        pickle.dump(result, f)
    plot_alignment(result, path.parent, channel_idx=channel_idx, sfreq=sfreq)
    _plot_topobutterfly_weights(result, path.parent, sfreq=sfreq)
    _plot_topoarray_weights(result, path.parent, sfreq=sfreq)
