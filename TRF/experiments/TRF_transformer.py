"""
TRF_transformer.py (experiments/ version)
────────────────────────────────────────────────────────────────────────────────
Transformer-based neural encoding model: audio stimulus features -> per-timestep
predicted EEG. Same data loading / preprocessing / LOOCV protocol as
TRF_conv.py (dataset.PreparedSubject + dataset.TRFDataset, results.py output
schema) — only the feature -> EEG mapping and its training loop differ.

Architecture: a strided Conv1d audio encoder downsamples time by 2x, three
pre-norm transformer blocks (each attention restricted to a fixed lag window,
matching this project's TMIN/TMAX receptive-field convention) refine the
downsampled sequence, and a decoder upsamples back to the original T via
linear interpolation plus a skip connection. forward() accepts arbitrary T
(no fixed-size pooling / positional table / time-axis Linear), since held-out
evaluation runs a whole trial (thousands of samples) in one forward pass.

Run from musical-surprisal/TRF/experiments/:
    python TRF_transformer.py --config config.yaml

NOTE: requires PyTorch (pip install torch). GPU optional; CUDA -> MPS -> CPU.
"""

import os
import sys
from types import SimpleNamespace

import numpy as np
from scipy.stats import pearsonr

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

import matplotlib
matplotlib.use('Agg')   # non-interactive backend; safe on headless machines
import matplotlib.pyplot as plt

from config import load_config
import utils
from dataset import PreparedSubject
import results as res

# Config is loaded at import time so the model-architecture constants below
# derive from it, exactly as TRF_conv.py's do. CLI overrides (e.g. --sfreq,
# --tmin) are honored via sys.argv.
config = load_config(cli_args=sys.argv[1:])
SFREQ = config.sfreq
TMIN = config.tmin
TMAX = config.tmax


# ── Deep-learning knobs ──
DIM           = 64            # transformer / conv encoder width
DEPTH         = 3             # number of AttentionBlocks
HEADS         = 4
MLP_DIM       = 128
DROPOUT       = 0.1
AUDIO_ENCODER_STRIDE = 2      # AudioEncoder's strided conv downsamples T by this factor
EPOCHS        = 200
LR            = 1e-3
WEIGHT_DECAY  = 1e-3
EARLY_STOP_PATIENCE = 25      # epochs without validation-r improvement before stopping

# ── Windowing constants ── (same derivation as TRF_conv.py)
WINDOW_SEC     = 7.0          # window length in seconds
HOP_SEC        = 6.0          # hop (stride) in seconds
BATCH_SIZE     = 64           # windows per gradient step

WINDOW_SAMPLES = int(WINDOW_SEC * SFREQ)
HOP_SAMPLES    = int(HOP_SEC   * SFREQ)

# ── Attention lag window ──
# Decoupled from N_LAGS/LAG_MIN/LAG_MAX (which stay tied to config.tmin/tmax
# for the ridge/MNE/conv scripts) so this can be changed independently.
ATTN_TMIN = config.tmin   # -0.1 s
ATTN_TMAX = config.tmax   #  0.6 s
N_ATTN_LAGS  = int(round((ATTN_TMAX - ATTN_TMIN) * SFREQ)) + 1
ATTN_LAG_MIN = int(round(ATTN_TMIN * SFREQ))
ATTN_LAG_MAX = ATTN_LAG_MIN + N_ATTN_LAGS - 1

assert WINDOW_SEC >= (ATTN_TMAX - ATTN_TMIN), (
    f"WINDOW_SEC={WINDOW_SEC}s must be >= the attention window "
    f"({ATTN_TMAX - ATTN_TMIN}s).")

DEBUG = True
SEED  = 0


def _select_device():
    """Pick the best available backend: CUDA -> MPS (Apple Silicon) -> CPU."""
    if torch.cuda.is_available():
        return torch.device('cuda')
    if getattr(torch.backends, 'mps', None) is not None and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


DEVICE = _select_device()
print(f"Using device: {DEVICE}")

torch.manual_seed(SEED)
np.random.seed(SEED)

# ════════════════════════════════════════════════════════════════════════════════
# Model
# ════════════════════════════════════════════════════════════════════════════════
#
# Tensor convention: (batch, channels=features, time), matching TRFDataset.


class AudioEncoder(nn.Module):
    def __init__(self, n_features, dim, kernel_size=7):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_features, dim, kernel_size=kernel_size, padding=kernel_size // 2),
            nn.ELU(),
            nn.Conv1d(dim, dim, kernel_size=4, stride=2, padding=1),  # T -> ceil(T/2)
        )

    def forward(self, x):          # x: (B, n_features, T)
        return self.net(x)         # -> (B, dim, T')


class EEGDecoder(nn.Module):
    def __init__(self, dim, out_channels, kernel_size=7):
        super().__init__()
        self.skip_proj = nn.Conv1d(dim, dim, kernel_size=1)
        self.net = nn.Sequential(
            nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=kernel_size // 2),
            nn.GELU(),
            nn.Conv1d(dim, out_channels, kernel_size=1),
        )

    def forward(self, x, target_len, skip):
        # x, skip: (B, dim, T')
        x = F.interpolate(x, size=target_len, mode='linear', align_corners=False)
        skip = F.interpolate(self.skip_proj(skip), size=target_len,
                              mode='linear', align_corners=False)
        return self.net(x + skip)


class AttentionBlock(nn.Module):
    """Pre-norm transformer block whose attention is restricted to a fixed lag
    window: query position i attends only to key positions within
    [attn_lag_min, attn_lag_max] samples of i (converted to this block's
    token spacing). The mask is rebuilt every forward call since sequence
    length is not fixed."""

    def __init__(self, dim, samples_per_token, attn_lag_min, attn_lag_max,
                 heads=4, mlp_dim=128, dropout=0.1):
        super().__init__()
        self.samples_per_token = samples_per_token
        self.attn_lag_min = attn_lag_min   # samples
        self.attn_lag_max = attn_lag_max   # samples
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, mlp_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(mlp_dim, dim), nn.Dropout(dropout),
        )

    def _lag_mask(self, n_tokens, device):
        lag_min_tok = min(-1, round(self.attn_lag_min / self.samples_per_token))
        lag_max_tok = max(1, round(self.attn_lag_max / self.samples_per_token))
        idx = torch.arange(n_tokens, device=device)
        lag = idx[None, :] - idx[:, None]        # lag[i, j] = j - i
        keep = (lag >= lag_min_tok) & (lag <= lag_max_tok)
        mask = torch.zeros(n_tokens, n_tokens, device=device)
        mask.masked_fill_(~keep, float('-inf'))
        return mask

    def forward(self, x):                # x: (B, T', dim)
        mask = self._lag_mask(x.size(1), x.device)
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)
        x = x + attn_out
        x = x + self.ff(self.norm2(x))
        return x


class StimToEEGTransformer(nn.Module):
    def __init__(self, n_features, n_channels, attn_lag_min, attn_lag_max,
                 dim=64, depth=3, audio_encoder_stride=2, **block_kwargs):
        super().__init__()
        self.audio_encoder = AudioEncoder(n_features, dim)
        self.blocks = nn.ModuleList([
            AttentionBlock(dim, samples_per_token=audio_encoder_stride,
                            attn_lag_min=attn_lag_min, attn_lag_max=attn_lag_max,
                            **block_kwargs)
            for _ in range(depth)
        ])
        self.decoder = EEGDecoder(dim, n_channels)

    def forward(self, x):                 # x: (B, n_features, T), T arbitrary
        T_in = x.size(-1)
        z = self.audio_encoder(x).transpose(1, 2)   # (B, T', dim)
        for block in self.blocks:
            z = block(z)
        z = z.transpose(1, 2)                       # (B, dim, T')
        return self.decoder(z, target_len=T_in, skip=z)


# ════════════════════════════════════════════════════════════════════════════════
# Effective-kernel extraction — this model has no single linear kernel (attention
# + nonlinear FF blocks), so an empirical impulse-response probe stands in for
# TRF_conv.py's extract_kernel. See TRF_conv.py for the identical helper.
# ════════════════════════════════════════════════════════════════════════════════

def extract_impulse_kernel(model, n_features, n_channels, lag_min, lag_max,
                            probe_len, device):
    """Effective TRF-like kernel via impulse-response probing: for each
    feature channel, feed a unit impulse (amplitude 1, all other features
    held at 0) through the trained model and read off its output relative
    to the impulse position. Valid for any model, linear or not -- it uses
    only the model's actual input/output mapping, not its internal weights,
    so there's no permutation-symmetry issue averaging across independently
    -initialized LOOCV folds the way raw hidden-unit weights would have.

    This is an amplitude-1 empirical impulse response, useful as an
    illustrative visualization -- not a literal linear-system property,
    since a nonlinear model's response can depend on impulse amplitude/sign
    and on what else is happening in its input (here: silence).

    probe_len must leave enough margin on both sides of the impulse to keep
    edge-padding artifacts out of the kept [lag_min, lag_max] window -- this
    model's strided AudioEncoder + linearly-interpolated EEGDecoder and its
    stacked AttentionBlocks can compound beyond ATTN_LAG_MIN/MAX's nominal
    per-block bound, so probe_len is set generously (see loocv_transformer)
    rather than assumed tight.

    Returns (n_channels, lag_max - lag_min + 1, n_features) ndarray, ascending
    in lag (index 0 = lag_min), matching build_result's weights convention.
    """
    impulse_pos = probe_len // 2
    n_lags = lag_max - lag_min + 1
    kernel = np.zeros((n_channels, n_lags, n_features), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for f in range(n_features):
            x = torch.zeros(1, n_features, probe_len, dtype=torch.float32, device=device)
            x[0, f, impulse_pos] = 1.0
            y = model(x).cpu().numpy()[0]                      # (n_channels, probe_len)
            kernel[:, :, f] = y[:, impulse_pos + lag_min : impulse_pos + lag_max + 1]
    return kernel


def average_kernel(kernels):
    """Average per-fold kernels; None if any fold's kernel is None."""
    if any(k is None for k in kernels):
        return None
    return np.mean(kernels, axis=0)


# ════════════════════════════════════════════════════════════════════════════════
# Training / evaluation — leave-one-trial-out, matching TRF_conv.py's protocol
# ════════════════════════════════════════════════════════════════════════════════

def _to_tensor(arr_2d):
    """(T, C) numpy -> (1, C, T) float32 tensor on DEVICE (for full-trial inference)."""
    return torch.from_numpy(
        np.ascontiguousarray(arr_2d.T[None].astype(np.float32))).to(DEVICE)


def _pearsonr_channels(pred, target):
    """Mean Pearson r across EEG channels. pred/target: (1, n_ch, T) torch tensors."""
    p = pred.detach().cpu().numpy()[0].T
    t = target.detach().cpu().numpy()[0].T
    rs = [pearsonr(p[:, c], t[:, c])[0] for c in range(p.shape[1])]
    return float(np.nanmean(rs))


def train_one_fold(ds, train_trial_ids, n_features, n_channels):
    """Train on the windows of `train_trial_ids` using mini-batch updates.

    ds : windowed TRFDataset — the DataLoader-ready window source.
    train_trial_ids : ordered list of trial indices used for training (the
        held-out LOOCV trial already excluded). The LAST id is the inner
        validation trial: its windows drive val-MSE monitoring and its FULL
        trial drives the Pearson-r early-stopping metric; the remaining ids
        supply the training windows.

    Returns: model, train_mse_history, val_mse_history, val_r_history
    """
    model = StimToEEGTransformer(
        n_features, n_channels, ATTN_LAG_MIN, ATTN_LAG_MAX,
        dim=DIM, depth=DEPTH, audio_encoder_stride=AUDIO_ENCODER_STRIDE,
        heads=HEADS, mlp_dim=MLP_DIM, dropout=DROPOUT,
    ).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    loss_fn = nn.MSELoss()

    # Inner validation split: last training trial held out (unchanged).
    inner_val_trial = train_trial_ids[-1]
    pure_train_trials = train_trial_ids[:-1]

    # Full inner-val trial tensors — Pearson-r early-stopping metric.
    val_trial = ds.trials[inner_val_trial]
    Xv_full = _to_tensor(np.column_stack([val_trial[k] for k in ds.feature_keys]))
    Yv_full = _to_tensor(val_trial['eeg'])

    # Training windows = every window whose source trial is a pure-train trial;
    # val windows (MSE monitoring only) = windows of the inner-val trial.
    train_window_idx = [w for ti in pure_train_trials for w in ds.windows_for_trial(ti)]
    val_window_idx = ds.windows_for_trial(inner_val_trial)

    train_loader = DataLoader(
        Subset(ds, train_window_idx),
        batch_size=BATCH_SIZE, shuffle=True, drop_last=False,
    )
    val_loader = DataLoader(
        Subset(ds, val_window_idx),
        batch_size=BATCH_SIZE, shuffle=False, drop_last=False,
    )

    train_mse_history, val_mse_history, val_r_history = [], [], []
    best_val_r, best_state, since = -np.inf, None, 0

    for epoch in range(EPOCHS):
        model.train()
        epoch_train_mse = []
        for X_batch, Y_batch in train_loader:
            X_batch = X_batch.to(DEVICE)
            Y_batch = Y_batch.to(DEVICE)
            opt.zero_grad()
            pred = model(X_batch)
            loss = loss_fn(pred, Y_batch)
            loss.backward()
            opt.step()
            epoch_train_mse.append(loss.item())

        model.eval()
        with torch.no_grad():
            val_mse_batches = []
            for X_batch, Y_batch in val_loader:
                X_batch = X_batch.to(DEVICE)
                Y_batch = Y_batch.to(DEVICE)
                val_mse_batches.append(loss_fn(model(X_batch), Y_batch).item())
            v_mse = float(np.mean(val_mse_batches))

            # Pearson r on the FULL validation trial — checkpoint metric.
            pred_full = model(Xv_full)
            v_r = _pearsonr_channels(pred_full, Yv_full)

        train_mse_history.append(float(np.mean(epoch_train_mse)))
        val_mse_history.append(v_mse)
        val_r_history.append(v_r)

        if v_r > best_val_r + 1e-6:
            best_val_r = v_r
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
            since = 0
        else:
            since += 1
            if since >= EARLY_STOP_PATIENCE:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, train_mse_history, val_mse_history, val_r_history


def loocv_transformer(ds, n_features, n_channels):
    """Leave-one-trial-out CV over the windowed TRFDataset `ds`.

    Returns (Y_pred_concat, Y_true_concat, trial_boundaries, kernels, lc_stats).
    Unlike TRF_conv.py's 'linear'/'separable' variants, this model has no
    single linear kernel to extract directly -- `kernels` instead holds one
    empirical impulse-response kernel per fold (extract_impulse_kernel,
    cropped to ATTN_LAG_MIN/ATTN_LAG_MAX), averaged by average_kernel() in
    main() the same way TRF_conv.py averages its per-fold kernels.
    """
    n_trials = ds.n_trials
    Y_pred_all, Y_true_all, trial_boundaries, kernels = [], [], [], []
    fold_train_mse, fold_val_mse, fold_val_r = [], [], []
    # Generous margin around the impulse so the strided AudioEncoder +
    # interpolated EEGDecoder, plus compounding across DEPTH stacked
    # AttentionBlocks, can't leak edge-padding artifacts into the kept
    # [ATTN_LAG_MIN, ATTN_LAG_MAX] window.
    PROBE_LEN = 400
    offset = 0

    for i in range(n_trials):
        # Training trials in the old X_tr order: every trial except held-out i.
        train_trial_ids = [j for j in range(n_trials) if j != i]
        # Leakage guard: the held-out trial is not in the training set.
        assert i not in train_trial_ids, f"Fold {i}: held-out trial leaked into training."

        if DEBUG:
            n_pure_tr = len(train_trial_ids) - 1
            n_tr_wins = sum(len(ds.windows_for_trial(k)) for k in train_trial_ids[:-1])
            n_val_wins = len(ds.windows_for_trial(train_trial_ids[-1]))
            heldout_n = ds.trial_lengths[i]
            print(f"  fold {i}:  train_trials={n_pure_tr}  "
                  f"train_windows={n_tr_wins}  "
                  f"val_windows={n_val_wins}  "
                  f"heldout_samples={heldout_n}")

        model, tr_mse, v_mse, v_r = train_one_fold(ds, train_trial_ids, n_features, n_channels)
        fold_train_mse.append(tr_mse)
        fold_val_mse.append(v_mse)
        fold_val_r.append(v_r)
        kernels.append(extract_impulse_kernel(
            model, n_features, n_channels, ATTN_LAG_MIN, ATTN_LAG_MAX,
            probe_len=PROBE_LEN, device=DEVICE))

        # Held-out eval on the full trial i — single forward pass, arbitrary T.
        held = ds.trials[i]
        X_test = np.column_stack([held[k] for k in ds.feature_keys])
        model.eval()
        with torch.no_grad():
            pred = model(_to_tensor(X_test)).cpu().numpy()[0].T   # (T, n_ch)
        Y_pred_all.append(pred)
        Y_true_all.append(held['eeg'])
        trial_boundaries.append((offset, offset + len(pred)))
        offset += len(pred)

        if DEBUG:
            print(f"    -> epochs={len(tr_mse)}, best_val_r={max(v_r):.4f}")

    max_epochs = max(len(h) for h in fold_train_mse)

    def _pad(histories):
        mat = np.full((len(histories), max_epochs), np.nan)
        for k, h in enumerate(histories):
            mat[k, :len(h)] = h
        return mat

    lc_stats = SimpleNamespace(
        mean_train_mse=np.nanmean(_pad(fold_train_mse), axis=0),
        std_train_mse=np.nanstd(_pad(fold_train_mse), axis=0),
        mean_val_mse=np.nanmean(_pad(fold_val_mse), axis=0),
        std_val_mse=np.nanstd(_pad(fold_val_mse), axis=0),
        mean_val_r=np.nanmean(_pad(fold_val_r), axis=0),
        std_val_r=np.nanstd(_pad(fold_val_r), axis=0),
        n_epochs=max_epochs,
    )
    return (np.concatenate(Y_pred_all), np.concatenate(Y_true_all),
            trial_boundaries, kernels, lc_stats)


# ════════════════════════════════════════════════════════════════════════════════
# Plots
# ════════════════════════════════════════════════════════════════════════════════

def plot_learning_curves(lc_stats, subject, feature_set, variant, save_dir):
    epochs = np.arange(1, lc_stats.n_epochs + 1)
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    fig.suptitle(
        f"Learning curves — {subject} | {feature_set} | {variant} (transformer)",
        fontsize=11, fontweight='bold')

    ax = axes[0]
    ax.plot(epochs, lc_stats.mean_train_mse, label='Train MSE', color='steelblue')
    ax.fill_between(epochs,
                    lc_stats.mean_train_mse - lc_stats.std_train_mse,
                    lc_stats.mean_train_mse + lc_stats.std_train_mse,
                    alpha=0.3, color='steelblue')
    ax.plot(epochs, lc_stats.mean_val_mse, label='Val MSE', color='darkorange')
    ax.fill_between(epochs,
                    lc_stats.mean_val_mse - lc_stats.std_val_mse,
                    lc_stats.mean_val_mse + lc_stats.std_val_mse,
                    alpha=0.3, color='darkorange')
    ax.set_ylabel('MSE', fontsize=10)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title('Optimization loss (MSE)', fontsize=10)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    ax = axes[1]
    ax.plot(epochs, lc_stats.mean_val_r, label='Val Pearson r', color='seagreen')
    ax.fill_between(epochs,
                    lc_stats.mean_val_r - lc_stats.std_val_r,
                    lc_stats.mean_val_r + lc_stats.std_val_r,
                    alpha=0.3, color='seagreen')
    ax.axhline(0, color='grey', linewidth=0.75, linestyle='--')
    ax.set_xlabel('Epoch', fontsize=10)
    ax.set_ylabel('Pearson r', fontsize=10)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title('Validation encoding quality — Pearson r (early-stopping criterion)',
                 fontsize=10)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    fname = save_dir / f"{subject}_{feature_set}_{variant}_transformer_learning_curves.png"
    plt.savefig(fname, dpi=150, bbox_inches='tight')
    plt.close(fig)
    if DEBUG:
        print(f"  Saved learning curves -> {fname}")


# ════════════════════════════════════════════════════════════════════════════════
# Main loop over subjects
# ════════════════════════════════════════════════════════════════════════════════

def main():
    save_dir = config.paths.save_dir
    os.makedirs(save_dir, exist_ok=True)

    hyperparams = {
        'DIM': DIM, 'DEPTH': DEPTH, 'HEADS': HEADS, 'MLP_DIM': MLP_DIM,
        'DROPOUT': DROPOUT, 'AUDIO_ENCODER_STRIDE': AUDIO_ENCODER_STRIDE,
        'EPOCHS': EPOCHS, 'LR': LR, 'WEIGHT_DECAY': WEIGHT_DECAY,
        'EARLY_STOP_PATIENCE': EARLY_STOP_PATIENCE,
        'WINDOW_SEC': WINDOW_SEC, 'HOP_SEC': HOP_SEC, 'BATCH_SIZE': BATCH_SIZE,
        'ATTN_LAG_MIN': ATTN_LAG_MIN, 'ATTN_LAG_MAX': ATTN_LAG_MAX,
        'N_ATTN_LAGS': N_ATTN_LAGS, 'SEED': SEED, 'DEVICE': str(DEVICE),
    }

    for SUBJECT in config.subjects:
        # Load raw EEG + run the feature_set-independent pipeline once per
        # subject (PreparedSubject); each feature_set below only reruns the
        # cheap per-feature_set z-scoring step, not the full preprocessing.
        eeg_path = config.paths.eeg_dir / config.eeg_filename_pattern.format(subject=SUBJECT)
        eeg_data = utils.load_subject_raw_eeg(
            eeg_path, SUBJECT, config.trial_to_stimulus.get(SUBJECT))
        prepared = PreparedSubject(SUBJECT, eeg_data, config, debug=DEBUG)

        for feature_set, feature_keys in config.feature_sets.items():
            ds = prepared.to_dataset(feature_set, window_samples=WINDOW_SAMPLES,
                                     hop_samples=HOP_SAMPLES)
            n_features = len(feature_keys)

            print(f"\n  {SUBJECT} | {feature_set} | variant=attn (transformer) "
                  f"| features={n_features} channels={ds.n_channels} "
                  f"| window={WINDOW_SAMPLES}smp hop={HOP_SAMPLES}smp batch={BATCH_SIZE}")

            Y_pred, Y_true, trial_boundaries, kernels, lc_stats = loocv_transformer(
                ds, n_features, ds.n_channels)
            weights = average_kernel(kernels)

            training_history = {
                'mean_train_mse': lc_stats.mean_train_mse, 'std_train_mse': lc_stats.std_train_mse,
                'mean_val_mse': lc_stats.mean_val_mse, 'std_val_mse': lc_stats.std_val_mse,
                'mean_val_r': lc_stats.mean_val_r, 'std_val_r': lc_stats.std_val_r,
                'n_epochs': lc_stats.n_epochs,
            }

            result = res.build_result(
                subject=SUBJECT, subject_type=ds.subject_type, feature_set=feature_set,
                feature_keys=feature_keys, model_family='transformer',
                model_variant='attn', channel_names=ds.channel_names,
                Y_true=Y_true, Y_pred=Y_pred, trial_boundaries=trial_boundaries,
                weights=weights, training_history=training_history,
                extra_meta={'hyperparams': hyperparams},
            )
            path = res.result_filename(
                save_dir, SUBJECT, 'transformer', feature_set, variant='attn')
            res.save_result(path, result)

            plot_learning_curves(lc_stats, SUBJECT, feature_set, 'attn', save_dir)

            print(f"  {SUBJECT} | {feature_set}: transformer (attn) "
                  f"mean r = {result['r_per_channel'].mean():.4f}")


if __name__ == '__main__':
    main()
