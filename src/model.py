"""
model.py
========
CCP / Phase 4-5: candidate models (Keras Sequential API), data augmentation,
training with timing, and evaluation helpers.

Input to every model: (64 frames, 323 features) = 321 landmark values + 2 hand-present flags.
All models output raw scores (logits) for the 100 known words; softmax is applied in the loss.
Logits are also needed for the energy score used in unknown-sign detection.
"""
import time

import numpy as np
import tensorflow as tf
import keras
from keras import layers

N_FRAMES, N_INPUT, N_COORD_FEATURES = 64, 323, 321


# ------------------------------------------------------------ candidates
def build_ann(n_classes, n_frames=N_FRAMES, n_input=N_INPUT):
    """C1: fully connected network on the flattened sequence (ignores time order)."""
    return keras.Sequential([
        keras.Input(shape=(n_frames, n_input)),
        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(128, activation="relu"),
        layers.Dense(n_classes),
    ], name="ANN")


def build_cnn1d(n_classes, n_frames=N_FRAMES, n_input=N_INPUT):
    """C2: 1D convolutions over time learn short motion patterns."""
    return keras.Sequential([
        keras.Input(shape=(n_frames, n_input)),
        layers.Conv1D(64, 5, padding="same", activation="relu"),
        layers.MaxPooling1D(2),
        layers.Conv1D(128, 3, padding="same", activation="relu"),
        layers.GlobalAveragePooling1D(),
        layers.Dropout(0.5),
        layers.Dense(n_classes),
    ], name="CNN1D")


def build_bilstm(n_classes, n_frames=N_FRAMES, n_input=N_INPUT):
    """C3: bidirectional LSTM reads the whole sign forwards and backwards."""
    return keras.Sequential([
        keras.Input(shape=(n_frames, n_input)),
        layers.Bidirectional(layers.LSTM(128, return_sequences=True)),
        layers.Dropout(0.3),
        layers.Bidirectional(layers.LSTM(64)),
        layers.Dropout(0.5),
        layers.Dense(n_classes),
    ], name="BiLSTM")


def build_bigru(n_classes, n_frames=N_FRAMES, n_input=N_INPUT):
    """C4: bidirectional GRU, fewer parameters than LSTM."""
    return keras.Sequential([
        keras.Input(shape=(n_frames, n_input)),
        layers.Bidirectional(layers.GRU(128, return_sequences=True)),
        layers.Dropout(0.3),
        layers.Bidirectional(layers.GRU(64)),
        layers.Dropout(0.5),
        layers.Dense(n_classes),
    ], name="BiGRU")


CANDIDATES = {"ANN": build_ann, "CNN1D": build_cnn1d, "BiLSTM": build_bilstm, "BiGRU": build_bigru}


# ---------------------------------------------------------- augmentation
def augment_landmarks(x, label):
    """Random rotation (+-15 deg), scaling (0.85-1.15), shift and small noise on the
    raw landmark coordinates of one clip (64, 323). Hand-present flags are unchanged."""
    coords = tf.reshape(x[:, :N_COORD_FEATURES], (N_FRAMES, N_COORD_FEATURES // 3, 3))
    flags = x[:, N_COORD_FEATURES:]
    angle = tf.random.uniform([], -np.pi / 12, np.pi / 12)
    scale = tf.random.uniform([], 0.85, 1.15)
    shift = tf.random.uniform([2], -0.1, 0.1)
    c, s = tf.cos(angle), tf.sin(angle)
    xy = coords[..., :2]
    rotated = tf.stack([c * xy[..., 0] - s * xy[..., 1], s * xy[..., 0] + c * xy[..., 1]], axis=-1)
    xy = rotated * scale + shift
    # keep "not detected" points (exact zeros after cleaning) at zero
    detected = tf.cast(tf.reduce_any(tf.not_equal(coords, 0.0), axis=-1, keepdims=True), tf.float32)
    xy = xy * detected
    z = coords[..., 2:] * scale
    coords = tf.concat([xy, z], axis=-1) + tf.random.normal(tf.shape(coords), stddev=0.01) * detected
    x = tf.concat([tf.reshape(coords, (N_FRAMES, N_COORD_FEATURES)), flags], axis=-1)
    return x, label


def make_dataset(X, y, mean, std, batch_size=32, augment=False, seed=42, transform=None):
    """tf.data pipeline: (optional) augmentation on the raw 323 landmark columns, then an
    optional feature `transform` (e.g. adding velocity), then standardisation with
    `mean`/`std` computed on the training set only."""
    mean = tf.constant(mean, tf.float32)
    std = tf.constant(std, tf.float32)

    def standardise(x, label):
        return (x - mean) / std, label

    ds = tf.data.Dataset.from_tensor_slices((X.astype(np.float32), y.astype(np.int32)))
    if augment:
        ds = ds.shuffle(len(X), seed=seed, reshuffle_each_iteration=True)
        # sequential map: random numbers are drawn in a fixed order, so a fixed seed gives repeatable runs
        ds = ds.map(augment_landmarks)
    if transform is not None:
        ds = ds.map(lambda x, label: (transform(x), label), num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.map(standardise, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def feature_stats(X_train):
    """Per-feature mean and standard deviation over all training frames."""
    flat = X_train.reshape(-1, X_train.shape[-1])
    mean = flat.mean(axis=0)
    std = flat.std(axis=0)
    std[std < 1e-6] = 1.0
    return mean.astype(np.float32), std.astype(np.float32)


# --------------------------------------------------------------- training
def train_candidate(name, X_tr, y_tr, X_va, y_va, n_classes, mean, std, seed=42,
                    epochs=100, batch_size=32, lr=1e-3, patience=15, verbose=0):
    """Build, train and time one candidate. Returns (model, history dict, info dict)."""
    keras.utils.set_random_seed(seed)
    model = CANDIDATES[name](n_classes)
    model.compile(optimizer=keras.optimizers.Adam(lr),
                  loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                  metrics=["accuracy"])
    train_ds = make_dataset(X_tr, y_tr, mean, std, batch_size, augment=True, seed=seed)
    val_ds = make_dataset(X_va, y_va, mean, std, batch_size)
    callbacks = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True)]
    t0 = time.time()
    hist = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks, verbose=verbose)
    train_seconds = time.time() - t0
    h = hist.history
    best_epoch = int(np.argmin(h["val_loss"])) + 1
    info = {"model": name, "seed": seed, "params": int(model.count_params()),
            "train_seconds": round(train_seconds, 1), "epochs_run": len(h["loss"]),
            "best_epoch": best_epoch}
    return model, h, info


def predict_logits(model, X, mean, std, batch_size=256):
    return model.predict((X - mean) / std, batch_size=batch_size, verbose=0)


def cpu_latency_ms(model, X_one, mean, std, repeats=50):
    """Median time to classify ONE clip on the CPU with the compiled model
    (what a deployed app would see; Python start-up costs are excluded by a warm-up)."""
    x = tf.constant(((X_one - mean) / std)[None].astype(np.float32))
    with tf.device("/CPU:0"):
        infer = tf.function(lambda inp: model(inp, training=False), reduce_retracing=True)
        for _ in range(5):                                   # warm-up (first call compiles)
            infer(x).numpy()
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            infer(x).numpy()
            times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times))


# ------------------------------------------------------------- metrics
def classification_metrics(logits, y):
    """Top-1, top-5 and macro-F1 over the words present in this test set."""
    from sklearn.metrics import f1_score
    pred = logits.argmax(axis=1)
    top5 = np.argsort(-logits, axis=1)[:, :5]
    return {"top1": float((pred == y).mean()),
            "top5": float(np.mean([t in row for t, row in zip(y, top5)])),
            "macro_f1": float(f1_score(y, pred, labels=np.unique(y), average="macro", zero_division=0))}


def energy_score(logits):
    """Higher = more likely a known sign (negative free energy, temperature 1)."""
    m = logits.max(axis=1, keepdims=True)
    return (np.log(np.exp(logits - m).sum(axis=1)) + m[:, 0])


def open_set_metrics(logits_known, y_known, logits_unknown, tau):
    """Known-word accuracy and unknown-word rejection, reported separately."""
    from sklearn.metrics import roc_auc_score
    s_k, s_u = energy_score(logits_known), energy_score(logits_unknown)
    pred = logits_known.argmax(axis=1)
    accepted = s_k >= tau
    return {"tau": float(tau),
            "unknown_rejection_rate": float((s_u < tau).mean()),
            "known_acceptance_rate": float(accepted.mean()),
            "known_correct_and_accepted": float(((pred == y_known) & accepted).mean()),
            "AUROC": float(roc_auc_score(np.r_[np.ones_like(s_k), np.zeros_like(s_u)], np.r_[s_k, s_u])),
            "FPR_at_95TPR": float((s_u >= np.quantile(s_k, 0.05)).mean())}
