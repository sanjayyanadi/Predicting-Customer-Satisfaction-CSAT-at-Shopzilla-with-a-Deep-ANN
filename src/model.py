"""Multi-input ANN: embeddings for categoricals, optional text branch, dense trunk.

Preprocessing (StringLookup / Normalization / TextVectorization) lives *inside* the
Keras model, so the saved artefact accepts raw strings + engineered numerics.
"""
import numpy as np
import tensorflow as tf
import keras
from keras import layers
from .features import CAT_COLS, NUM_COLS, TEXT_NUM_COLS

SCORES = tf.constant([1., 2., 3., 4., 5.])


def ordinal_aware_loss(lam=0.15):
    """Cross-entropy + lambda * squared error of the expected score.
    Predicting 1 when the truth is 5 costs more than predicting 4 when the truth is 5."""
    def loss(y_true, y_pred):
        ce = keras.losses.sparse_categorical_crossentropy(y_true, y_pred)
        y = tf.cast(tf.reshape(y_true, (-1,)), tf.float32) + 1.0
        exp = tf.reduce_sum(y_pred * SCORES, axis=-1)
        return ce + lam * tf.square(exp - y)
    return loss


def emb_dim(n):
    return int(min(24, max(2, round(1.6 * n ** 0.56))))


def build_model(X_train, use_text=False, min_count=20, lr=1e-3, lam=0.15,
                units=(256, 128, 64), dropout=0.3, max_tokens=8000, seq_len=30, seed=42):
    keras.utils.set_random_seed(seed)
    inputs, branches = {}, []

    for c in CAT_COLS:
        vc = X_train[c].value_counts()
        vocab = vc[vc >= min_count].index.tolist()
        inp = keras.Input(shape=(1,), dtype="string", name=c)
        idx = layers.StringLookup(vocabulary=vocab, num_oov_indices=1, name=f"lookup_{c}")(inp)
        e = layers.Embedding(len(vocab) + 1, emb_dim(len(vocab) + 1), name=f"emb_{c}")(idx)
        e = layers.SpatialDropout1D(0.1)(e)
        branches.append(layers.Flatten()(e))
        inputs[c] = inp

    num_cols = NUM_COLS + (TEXT_NUM_COLS if use_text else [])
    num_in = keras.Input(shape=(len(num_cols),), name="num")
    norm = layers.Normalization(name="norm")
    norm.adapt(X_train[num_cols].values.astype("float32"))
    branches.append(layers.Dense(32, activation="relu")(norm(num_in)))
    inputs["num"] = num_in

    if use_text:
        t_in = keras.Input(shape=(1,), dtype="string", name="remarks")
        tv = layers.TextVectorization(max_tokens=max_tokens, output_sequence_length=seq_len,
                                      ngrams=None, name="text_vec")
        tv.adapt(tf.data.Dataset.from_tensor_slices(X_train["remarks"].astype(str).tolist()).batch(2048))
        t = layers.Embedding(max_tokens, 48, mask_zero=False, name="emb_text")(tv(t_in))
        t = layers.Concatenate()([layers.GlobalAveragePooling1D()(t), layers.GlobalMaxPooling1D()(t)])
        branches.append(layers.Dense(48, activation="relu")(layers.Dropout(0.3)(t)))
        inputs["remarks"] = t_in

    x = layers.Concatenate()(branches)
    for i, u in enumerate(units):
        x = layers.Dense(u, kernel_regularizer=keras.regularizers.l2(1e-5), name=f"trunk_{i}")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.Dropout(dropout)(x)
    out = layers.Dense(5, activation="softmax", name="csat_probs")(x)

    model = keras.Model(inputs, out, name="csat_ann_text" if use_text else "csat_ann")
    model.compile(optimizer=keras.optimizers.Adam(lr),
                  loss=ordinal_aware_loss(lam) if lam > 0 else "sparse_categorical_crossentropy",
                  metrics=["sparse_categorical_accuracy"])
    return model


def _str(col):
    """Column -> (n,1) string tensor (Keras rejects object/U dtypes; a tf string tensor works)."""
    return tf.constant(col.astype(str).tolist(), dtype=tf.string, shape=(len(col), 1))


def to_inputs(X, use_text=False):
    d = {c: _str(X[c]) for c in CAT_COLS}
    num_cols = NUM_COLS + (TEXT_NUM_COLS if use_text else [])
    d["num"] = X[num_cols].values.astype("float32")
    if use_text:
        d["remarks"] = _str(X["remarks"])
    return d


def class_sample_weights(y, power=0.5):
    """Softened inverse-frequency weights (power=1 -> fully balanced)."""
    cnt = np.bincount(y, minlength=5).astype(float)
    w = (cnt.sum() / (5 * cnt)) ** power
    return w[y], dict(enumerate(w))


def class_weight_vec(y, power=0.5):
    cnt = np.bincount(y, minlength=5).astype(float)
    return (cnt.sum() / (5 * cnt)) ** power


def fit(model, Xtr, ytr, Xva, yva, use_text=False, epochs=60, batch=512, verbose=0):
    sw, _ = class_sample_weights(ytr)
    cbs = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
           keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5)]
    return model.fit(to_inputs(Xtr, use_text), ytr, sample_weight=sw,
                     validation_data=(to_inputs(Xva, use_text), yva),
                     epochs=epochs, batch_size=batch, callbacks=cbs, verbose=verbose)
