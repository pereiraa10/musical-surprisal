"""
linear_trainers.py — pooled multi-subject fitting for the three closed-form/
coordinate-descent TRF families (sklearn_ridge, mne_ridge, boosting), plugged
into run_common.run_fold via each MODEL_REGISTRY entry's `trainer` key
instead of training_harness.train_pooled.

Why a separate module instead of teaching train_pooled about these: ridge and
boosting are fit in one closed-form/coordinate-descent shot on the WHOLE
pooled training set, not by epoch-based SGD over windowed minibatches --
there is no DataLoader, no model.train()/backward(), no early stopping over
epochs. What every downstream consumer (training_harness.evaluate_full_trials,
null_baseline_mismatched_stimulus.compute_null_stats, res.build_result) does
still expect is uniform: a `model` that is callable as
model(x) -> tensor (see TRF_conv._to_tensor's (1, n_features, T) -> (1,
n_channels, T) contract) and has a no-op-safe .eval(). Each trainer here
returns such an adapter, so nothing downstream of run_fold's per-variant
block needed to change.

Reuses each family's own already-validated math instead of re-deriving it:
TRF_sklearn.build_design_matrix/average_weights, TRF_mne's ReceptiveField
usage, TRF_boosting.extract_weights. Only the "how is train/val decided"
part differs (the paradigm's fixed Fold.train_keys/val_keys, pooled across
every subject in the fold, instead of per-subject LOOCV).

pairing_table (see null_baseline_mismatched_stimulus.NullPairingTable):
when not None, `_feature_matrix` substitutes the mismatched-stimulus feature
array in place of the real one -- used for both training AND the boosting
val-r probe below, so a linear family's null baseline genuinely trains on
wrong pairing like the gradient families' does, not just evaluates against
it post hoc.
"""

import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import pearsonr
from mne.decoding import ReceptiveField
from sklearn.linear_model import Ridge
import eelbrain

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # experiments/, not a package

import TRF_sklearn
import TRF_mne
import TRF_boosting
from TRF_conv import _to_tensor


def _feature_matrix(ds_by_subject, subject, trial_idx, feature_keys, pairing_table):
    """(T, n_features) ndarray for one trial: the real features, or (when
    pairing_table is given) the precomputed mismatched-stimulus substitute --
    see null_baseline_mismatched_stimulus.NullPairingTable."""
    if pairing_table is not None:
        return pairing_table.pairing[(subject, trial_idx)]
    t = ds_by_subject[subject].trials[trial_idx]
    return np.column_stack([t[k] for k in feature_keys])


def _eeg(ds_by_subject, subject, trial_idx):
    return ds_by_subject[subject].trials[trial_idx]['eeg']


def _mean_r(Y_true, Y_pred):
    return float(np.mean([
        pearsonr(Y_true[:, c], Y_pred[:, c])[0] for c in range(Y_true.shape[1])
    ]))


# ════════════════════════════════════════════════════════════════════════════
# sklearn_ridge — explicit Toeplitz lag matrix, closed-form ridge
# ════════════════════════════════════════════════════════════════════════════

class SklearnRidgeAdapter:
    def __init__(self, W, feature_keys, tmin, tmax, sfreq, n_lags):
        self.W = W   # (n_features*n_lags, n_channels)
        self.feature_keys = feature_keys
        self.tmin, self.tmax, self.sfreq = tmin, tmax, sfreq
        self.weights = TRF_sklearn.average_weights([W.T], len(feature_keys), n_lags)

    def eval(self):
        pass

    def __call__(self, x_tensor):
        X = x_tensor.detach().cpu().numpy()[0].T   # (T, n_features)
        features = {k: X[:, j] for j, k in enumerate(self.feature_keys)}
        Phi = TRF_sklearn.build_design_matrix(features, self.tmin, self.tmax, self.sfreq)
        Y_pred = Phi @ self.W                       # (T, n_channels)
        return torch.from_numpy(Y_pred.T[None].astype(np.float32)).to(x_tensor.device)


def train_sklearn_ridge(entry, variant, ds_by_subject, train_keys, val_keys, feature_keys,
                         n_channels, config, debug, pairing_table=None):
    tmin, tmax, sfreq = config.tmin, config.tmax, config.sfreq
    n_lags = int(round((tmax - tmin) * sfreq)) + 1

    def design_and_y(keys):
        Phi_list, Y_list = [], []
        for subject, trial_idx in keys:
            X = _feature_matrix(ds_by_subject, subject, trial_idx, feature_keys, pairing_table)
            features = {k: X[:, j] for j, k in enumerate(feature_keys)}
            Phi_list.append(TRF_sklearn.build_design_matrix(features, tmin, tmax, sfreq))
            Y_list.append(_eeg(ds_by_subject, subject, trial_idx))
        return Phi_list, Y_list

    Phi_train_list, Y_train_list = design_and_y(train_keys)
    Phi_val_list, Y_val_list = design_and_y(val_keys)

    Phi_train_full = np.concatenate(Phi_train_list)
    Y_train_full = np.concatenate(Y_train_list)
    p = Phi_train_full.shape[1]
    XTX = Phi_train_full.T @ Phi_train_full
    XTY = Phi_train_full.T @ Y_train_full

    best_alpha, best_r, best_W, alpha_r = TRF_sklearn.RIDGE_ALPHAS[0], -np.inf, None, {}
    for alpha in TRF_sklearn.RIDGE_ALPHAS:
        W = np.linalg.solve(XTX + alpha * np.eye(p), XTY)
        r_folds = [_mean_r(Y_i, Phi_i @ W) for Phi_i, Y_i in zip(Phi_val_list, Y_val_list)]
        avg_r = float(np.mean(r_folds))
        alpha_r[float(alpha)] = avg_r
        if avg_r > best_r:
            best_r, best_alpha, best_W = avg_r, alpha, W

    if debug:
        print(f"    [sklearn_ridge] selected alpha={best_alpha:.2e} (val r={best_r:.4f})")

    adapter = SklearnRidgeAdapter(best_W, feature_keys, tmin, tmax, sfreq, n_lags)
    adapter.best_alpha = float(best_alpha)
    adapter.alpha_selection = alpha_r
    return adapter, [], [], [best_r]


# ════════════════════════════════════════════════════════════════════════════
# mne_ridge — mne.decoding.ReceptiveField's own internal lag matrix
# ════════════════════════════════════════════════════════════════════════════

class MneRidgeAdapter:
    def __init__(self, rf):
        self.rf = rf
        self.weights = TRF_mne.average_weights([rf.coef_])

    def eval(self):
        pass

    def __call__(self, x_tensor):
        X = x_tensor.detach().cpu().numpy()[0].T   # (T, n_features)
        Y_pred = self.rf.predict(X)                 # (T, n_channels)
        return torch.from_numpy(Y_pred.T[None].astype(np.float32)).to(x_tensor.device)


def train_mne_ridge(entry, variant, ds_by_subject, train_keys, val_keys, feature_keys,
                     n_channels, config, debug, pairing_table=None):
    tmin, tmax, sfreq = config.tmin, config.tmax, config.sfreq

    def stack(keys):
        Xs, Ys = [], []
        for subject, trial_idx in keys:
            Xs.append(_feature_matrix(ds_by_subject, subject, trial_idx, feature_keys, pairing_table))
            Ys.append(_eeg(ds_by_subject, subject, trial_idx))
        return Xs, Ys

    X_train_list, Y_train_list = stack(train_keys)
    X_val_list, Y_val_list = stack(val_keys)
    # Raw (unlagged) concatenation across pooled train trials -- ReceptiveField
    # builds its own lag matrix over this; matches TRF_mne.loocv_mne's existing
    # convention (same minor cross-trial-boundary bleed it already accepts).
    X_train_full = np.concatenate(X_train_list)
    Y_train_full = np.concatenate(Y_train_list)

    best_alpha, best_r, best_rf, alpha_r = TRF_mne.RIDGE_ALPHAS[0], -np.inf, None, {}
    for alpha in TRF_mne.RIDGE_ALPHAS:
        rf = ReceptiveField(tmin, tmax, sfreq, feature_names=feature_keys,
                             estimator=Ridge(alpha=alpha, fit_intercept=False))
        rf.fit(X_train_full, Y_train_full)
        r_folds = [_mean_r(Y_i, rf.predict(X_i)) for X_i, Y_i in zip(X_val_list, Y_val_list)]
        avg_r = float(np.mean(r_folds))
        alpha_r[float(alpha)] = avg_r
        if avg_r > best_r:
            best_r, best_alpha, best_rf = avg_r, alpha, rf

    if debug:
        print(f"    [mne_ridge] selected alpha={best_alpha:.2e} (val r={best_r:.4f})")

    adapter = MneRidgeAdapter(best_rf)
    adapter.best_alpha = float(best_alpha)
    adapter.alpha_selection = alpha_r
    return adapter, [], [], [best_r]


# ════════════════════════════════════════════════════════════════════════════
# boosting — eelbrain coordinate-descent boosting, pooled across subjects
# ════════════════════════════════════════════════════════════════════════════

def _boosting_dataset(ds_by_subject, keys, feature_keys, sfreq, pairing_table=None):
    """Build a fresh eelbrain Dataset for eelbrain.boosting() out of raw
    per-trial numpy arrays in ds_by_subject, pooled across every (subject,
    trial_idx) in `keys` -- NOT by slicing/combining subjects' own
    PreparedSubject.events (which would need eelbrain.combine across
    differently-owned Datasets and, for the null baseline, in-place column
    substitution on a Dataset we don't want to risk mutating). Ragged
    per-trial NDVar-list columns, same construction utils.py itself uses for
    events['envelope']/events['onsets'] (see utils.align_stimulus_and_idyom):
    a plain Python list of NDVars of potentially different lengths, assigned
    directly as a Dataset column.
    """
    sensor = next(iter(ds_by_subject.values())).sensor_dim
    eeg_list = []
    feat_lists = {k: [] for k in feature_keys}
    for subject, trial_idx in keys:
        eeg = _eeg(ds_by_subject, subject, trial_idx)                          # (T, n_ch)
        X = _feature_matrix(ds_by_subject, subject, trial_idx, feature_keys, pairing_table)
        T = eeg.shape[0]
        time_axis = eelbrain.UTS(0, 1 / sfreq, T)
        eeg_list.append(eelbrain.NDVar(eeg.T, (sensor, time_axis), name='eeg'))
        for j, k in enumerate(feature_keys):
            feat_lists[k].append(eelbrain.NDVar(X[:, j], (time_axis,), name=k))

    ds = eelbrain.Dataset()
    ds['trial'] = eelbrain.Var(np.arange(len(keys)))
    ds['eeg'] = eeg_list
    for k in feature_keys:
        ds[k] = feat_lists[k]
    return ds


class BoostingAdapter:
    def __init__(self, h_list, feature_keys, sfreq):
        self.h_list = h_list
        self.feature_keys = feature_keys
        self.sfreq = sfreq

    def eval(self):
        pass

    def __call__(self, x_tensor):
        X = x_tensor.detach().cpu().numpy()[0].T   # (T, n_features)
        T = X.shape[0]
        time_axis = eelbrain.UTS(0, 1 / self.sfreq, T)
        x_ndvars = [eelbrain.NDVar(X[:, j], (time_axis,), name=k)
                    for j, k in enumerate(self.feature_keys)]
        y_pred = eelbrain.convolve(self.h_list, x_ndvars)
        Y_pred = y_pred.get_data(('sensor', 'time')).T   # (T, n_channels)
        return torch.from_numpy(Y_pred.astype(np.float32).T[None]).to(x_tensor.device)


def train_boosting(entry, variant, ds_by_subject, train_keys, val_keys, feature_keys,
                    n_channels, config, debug, pairing_table=None):
    sfreq = config.sfreq
    train_ds = _boosting_dataset(ds_by_subject, train_keys, feature_keys, sfreq, pairing_table)

    # boosting's own internal partitions/test=True partitioning is its
    # regularization/stopping mechanism -- it has no external-val-set hook,
    # so fold.val_keys aren't used for model selection here (only for the
    # val_r probe below, computed post hoc for parity with the other
    # families' training_history).
    #
    # eelbrain's split_data only requires partitions to evenly divide
    # n_cases when partitions > n_cases (it then subdivides each trial);
    # with partitions <= n_cases (always true here for a real, non-smoke-test
    # pooled fold of hundreds of trials) cases are grouped with no
    # divisibility constraint at all -- see eelbrain._trf.shared.split_data.
    # min(...) only matters for --smoke-test's tiny shrunk folds (a handful
    # of pooled trials), where TRF_boosting.PARTITIONS (10) could otherwise
    # exceed n_cases and hit that divisibility requirement.
    n_train_cases = len(train_ds['trial'])
    partitions = max(3, min(n_train_cases, TRF_boosting.PARTITIONS))
    trf_cv = eelbrain.boosting(
        'eeg', feature_keys, config.tmin, config.tmax, data=train_ds,
        basis=TRF_boosting.BASIS, partitions=partitions,
        test=True, error=TRF_boosting.ERROR)

    h_list = trf_cv.h if isinstance(trf_cv.h, (list, tuple)) else [trf_cv.h]
    adapter = BoostingAdapter(h_list, feature_keys, sfreq)
    adapter.weights = TRF_boosting.extract_weights(trf_cv, feature_keys)

    r_vals = []
    for subject, trial_idx in val_keys:
        X = _feature_matrix(ds_by_subject, subject, trial_idx, feature_keys, pairing_table)
        Y_true = _eeg(ds_by_subject, subject, trial_idx)
        Y_pred = adapter(_to_tensor(X)).cpu().numpy()[0].T
        r_vals.append(_mean_r(Y_true, Y_pred))
    val_r = float(np.mean(r_vals)) if r_vals else float('nan')

    if debug:
        print(f"    [boosting] trf_cv.r mean={trf_cv.r.get_data('sensor').mean():.4f} "
              f"val_r(pooled convolve)={val_r:.4f}")

    return adapter, [], [], [val_r]
