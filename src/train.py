"""
train.py
========
Phase 4 - Random Forest baseline.
Phase 5 - training the Keras Sequential candidates, including feature-variant ablations.

Model definitions and the data pipeline live in model.py; data loading in data_loader.py.
"""
import time

import numpy as np
import tensorflow as tf
import keras

import model as M

# ---------------------------------------------------------- Phase 4: baseline
def summary_features(X):
    """Mean, standard deviation, minimum and maximum of every feature over time.
    This ignores frame order, like the classical systems in the literature."""
    return np.concatenate([X.mean(1), X.std(1), X.min(1), X.max(1)], axis=1)


def train_random_forest(X_tr, y_tr, seed=42, n_estimators=500):
    from sklearn.ensemble import RandomForestClassifier
    rf = RandomForestClassifier(n_estimators=n_estimators, random_state=seed, n_jobs=-1)
    t0 = time.time()
    rf.fit(summary_features(X_tr), y_tr)
    return rf, time.time() - t0


def rf_logits(rf, X, n_classes):
    """Log-probabilities in a (N, n_classes) array, so RF and Keras models share the same metrics."""
    proba = rf.predict_proba(summary_features(X))
    out = np.full((len(X), n_classes), -1e9, dtype=np.float64)
    out[:, rf.classes_] = np.log(proba + 1e-9)
    return out


def rf_cpu_latency_ms(rf, X_one, repeats=20):
    """Median time for ONE clip on one CPU core (feature summary + prediction)."""
    n_jobs, rf.n_jobs = rf.n_jobs, 1
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        rf.predict_proba(summary_features(X_one[None]))
        times.append((time.perf_counter() - t0) * 1000)
    rf.n_jobs = n_jobs
    return float(np.median(times))


# ------------------------------------------------- feature variants in TensorFlow
def tf_variant(name):
    """The TensorFlow version of data_loader.FEATURE_VARIANTS, applied after augmentation."""
    if name == "base":
        return None
    if name == "no_face":
        return lambda x: tf.concat([x[:, :201], x[:, 321:]], axis=-1)
    if name == "velocity":
        def add_velocity(x):
            c = x[:, :321]
            v = c - tf.concat([c[:1], c[:-1]], axis=0)
            return tf.concat([x, v], axis=-1)
        return add_velocity
    raise ValueError(name)


# ------------------------------------------------------- Phase 5: deep models
def train_model(name, X_tr, y_tr, X_va, y_va, n_classes, seed=42, variant="base", augment=True,
                epochs=100, batch_size=32, lr=1e-3, patience=15, verbose=0):
    """Train one Keras Sequential candidate on base (64, 323) inputs.
    `variant` changes the features after augmentation (ablations); `augment=False` switches augmentation off.
    Returns the model, its training history and an info dict (params, time, epochs, feature stats)."""
    import data_loader as D
    keras.utils.set_random_seed(seed)
    to_variant = D.FEATURE_VARIANTS[variant]
    mean, std = M.feature_stats(to_variant(X_tr))
    n_input = len(mean)
    model = M.CANDIDATES[name](n_classes, n_input=n_input)
    model.compile(optimizer=keras.optimizers.Adam(lr),
                  loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                  metrics=["accuracy"])
    transform = tf_variant(variant)
    train_ds = M.make_dataset(X_tr, y_tr, mean, std, batch_size, augment=augment, seed=seed, transform=transform)
    val_ds = M.make_dataset(X_va, y_va, mean, std, batch_size, transform=transform)
    callbacks = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True)]
    t0 = time.time()
    hist = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks, verbose=verbose)
    h = {k: [float(v) for v in vals] for k, vals in hist.history.items()}
    info = {"model": name, "seed": seed, "variant": variant, "augment": augment, "n_input": n_input,
            "params": int(model.count_params()), "train_seconds": round(time.time() - t0, 1),
            "epochs_run": len(h["loss"]), "best_epoch": int(np.argmin(h["val_loss"])) + 1}
    return model, h, info, (mean, std)


def logits_for(model, X, mean, std, variant="base", batch_size=256):
    """Raw scores for clips X (base features), after the same variant transform and standardisation."""
    import data_loader as D
    Xv = D.FEATURE_VARIANTS[variant](X)
    return model.predict((Xv - mean) / std, batch_size=batch_size, verbose=0)


def cpu_latency_ms(model, X_one, mean, std, variant="base"):
    import data_loader as D
    return M.cpu_latency_ms(model, D.FEATURE_VARIANTS[variant](X_one[None])[0], mean, std)
