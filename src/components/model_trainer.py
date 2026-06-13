import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, backend as K
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
 
CHARACTERS  = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
NUM_CLASSES = len(CHARACTERS) + 1
BLANK_INDEX = 0
 
IMG_HEIGHT   = 100
IMG_WIDTH    = 200
MAX_TEXT_LEN = 6
 
 
class CTCLayer(layers.Layer):
    def call(self, y_true, y_pred, input_length, label_length):
        loss = K.ctc_batch_cost(y_true, y_pred, input_length, label_length)
        self.add_loss(loss)
        return y_pred
 
 
def residual_block(x, filters, stride=1):
    shortcut = x
    x = layers.Conv2D(filters, 3, strides=stride, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
 
    if stride != 1 or shortcut.shape[-1] != filters:
        shortcut = layers.Conv2D(filters, 1, strides=stride, padding="same", use_bias=False)(shortcut)
        shortcut = layers.BatchNormalization()(shortcut)
 
    x = layers.Add()([x, shortcut])
    x = layers.Activation("relu")(x)
    return x
 
 
def build_crnn(img_height=IMG_HEIGHT, img_width=IMG_WIDTH, num_classes=NUM_CLASSES):
    img_input    = layers.Input(shape=(img_height, img_width, 1), name="image")
    labels       = layers.Input(shape=(MAX_TEXT_LEN,),            name="labels",       dtype="int64")
    input_length = layers.Input(shape=(1,),                       name="input_length", dtype="int64")
    label_length = layers.Input(shape=(1,),                       name="label_length", dtype="int64")
 
    x = layers.Conv2D(32, 3, padding="same", use_bias=False)(img_input)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)
 
    x = residual_block(x, 64)
    x = layers.MaxPooling2D((2, 1))(x)
 
    x = residual_block(x, 128)
    x = residual_block(x, 128)
    x = layers.MaxPooling2D((2, 1))(x)
 
    x = residual_block(x, 256)
    x = layers.MaxPooling2D((2, 1))(x)
 
    x = layers.Permute((2, 1, 3))(x)
    x = layers.TimeDistributed(layers.Flatten())(x)
    x = layers.TimeDistributed(layers.Dense(256, activation="relu"))(x)
    x = layers.Dropout(0.3)(x)
 
    x = layers.Bidirectional(layers.LSTM(256, return_sequences=True, dropout=0.2))(x)
    x = layers.Bidirectional(layers.LSTM(128, return_sequences=True, dropout=0.2))(x)
 
    prediction = layers.Dense(num_classes, activation="softmax", name="prediction")(x)
    ctc_output = CTCLayer(name="ctc")(labels, prediction, input_length, label_length)
 
    training_model = models.Model(
        inputs=[img_input, labels, input_length, label_length],
        outputs=ctc_output,
        name="CRNN_CTC_train",
    )
    inference_model = models.Model(
        inputs=img_input,
        outputs=prediction,
        name="CRNN_CTC_infer",
    )
    return training_model, inference_model
 
 
def _rotate_image(image, angle):
    cos_a = tf.math.cos(angle)
    sin_a = tf.math.sin(angle)
    h = tf.cast(tf.shape(image)[0], tf.float32)
    w = tf.cast(tf.shape(image)[1], tf.float32)
    cx, cy = w / 2.0, h / 2.0
 
    transform = tf.reshape(tf.stack([
        cos_a, -sin_a, cx - cx * cos_a + cy * sin_a,
        sin_a,  cos_a, cy - cx * sin_a - cy * cos_a,
        0.0, 0.0,
    ]), [1, 8])
 
    image_4d = tf.expand_dims(image, 0)
    rotated = tf.raw_ops.ImageProjectiveTransformV3(
        images=image_4d,
        transforms=transform,
        output_shape=tf.shape(image_4d)[1:3],
        interpolation="BILINEAR",
        fill_mode="REFLECT",
        fill_value=0.0,
    )
    return tf.squeeze(rotated, axis=0)
 
 
def augment_image(image):
    if len(image.shape) == 2:
        image = tf.expand_dims(image, axis=-1)
    image = tf.image.random_brightness(image, max_delta=0.2)
    image = tf.image.random_contrast(image, lower=0.8, upper=1.2)
    angle = tf.random.uniform([], minval=-0.175, maxval=0.175)
    image = _rotate_image(image, angle)
    noise = tf.random.normal(tf.shape(image), mean=0.0, stddev=0.03)
    image = tf.clip_by_value(image + noise, 0.0, 1.0)
    return image
 
 
def build_tf_dataset(X, y_encoded, y_lengths, batch_size=32, augment=False):
    N = len(y_lengths)
    if X.shape[0] != N or y_encoded.shape[0] != N:
        raise ValueError(
            f"Array size mismatch: X={X.shape[0]}, "
            f"y_encoded={y_encoded.shape[0]}, y_lengths={N}"
        )
 
    output_width  = IMG_WIDTH // 2
    input_lengths = np.full((N, 1), fill_value=output_width, dtype=np.int64)
 
    dataset = tf.data.Dataset.from_tensor_slices((
        {
            "image":        X,
            "labels":       y_encoded.astype(np.int64),
            "input_length": input_lengths,
            "label_length": y_lengths.reshape(-1, 1).astype(np.int64),
        },
        np.zeros(N, dtype=np.float32),
    ))
 
    if augment:
        dataset = dataset.map(
            lambda x, y: ({**x, "image": augment_image(x["image"])}, y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
 
    dataset = (
        dataset
        .shuffle(buffer_size=min(N, 2000))
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )
    return dataset
 
 
def prepare_images(X_raw):
    print(f"Raw image shape: {X_raw.shape}, dtype: {X_raw.dtype}")
 
    if X_raw.dtype == np.uint8:
        X_raw = X_raw.astype(np.float32) / 255.0
    else:
        X_raw = X_raw.astype(np.float32)
 
    if X_raw.ndim == 3:
        X_raw = X_raw[..., np.newaxis]
 
    if X_raw.shape[-1] == 3:
        X_raw = np.mean(X_raw, axis=-1, keepdims=True)
 
    if X_raw.shape[1] != IMG_HEIGHT or X_raw.shape[2] != IMG_WIDTH:
        print(f"Resizing {X_raw.shape[1:3]} -> ({IMG_HEIGHT}, {IMG_WIDTH})...")
        X_raw = tf.image.resize(X_raw, [IMG_HEIGHT, IMG_WIDTH]).numpy()
 
    print(f"Prepared image shape: {X_raw.shape}")
    return X_raw.astype(np.float32)
 
 
class ModelTrainer:
    def __init__(self):
        os.makedirs("artifacts", exist_ok=True)
        self.train_model_path = os.path.join("artifacts", "model_train.keras")
        self.infer_model_path = os.path.join("artifacts", "model_infer.keras")
 
    def initiate_model_training(self):
        print("Loading preprocessed data...")
        X_raw   = np.load(os.path.join("artifacts", "X_train.npy"))
        y_train = np.load(os.path.join("artifacts", "y_train.npy"))
 
        if os.path.exists(os.path.join("artifacts", "y_lengths.npy")):
            y_lengths = np.load(os.path.join("artifacts", "y_lengths.npy"))
        else:
            y_lengths = (y_train != -1).sum(axis=1).astype(np.int64)
 
        X_train = prepare_images(X_raw)
 
        N = min(X_train.shape[0], y_train.shape[0], len(y_lengths))
        X_train   = X_train[:N]
        y_train   = y_train[:N]
        y_lengths = y_lengths[:N]
        print(f"Dataset: {N} total samples")
 
        split  = int(0.9 * N)
        X_tr,  X_val  = X_train[:split],   X_train[split:]
        y_tr,  y_val  = y_train[:split],   y_train[split:]
        yl_tr, yl_val = y_lengths[:split], y_lengths[split:]
        print(f"Train: {len(X_tr)}   Val: {len(X_val)}")
 
        train_ds = build_tf_dataset(X_tr,  y_tr,  yl_tr,  batch_size=32, augment=True)
        val_ds   = build_tf_dataset(X_val, y_val, yl_val, batch_size=32, augment=False)
 
        print("Building CRNN + CTC model...")
        training_model, inference_model = build_crnn()
        training_model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3, clipnorm=1.0)
        )
        training_model.summary()
 
        callbacks = [
            EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True),
            ModelCheckpoint(self.train_model_path, monitor="val_loss", save_best_only=True),
            ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6),
        ]
 
        print("Training...")
        training_model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=80,
            callbacks=callbacks,
        )
 
        inference_model.save(self.infer_model_path)
        print(f"Inference model saved -> {self.infer_model_path}")
 
 
if __name__ == "__main__":
    trainer = ModelTrainer()
    trainer.initiate_model_training()
 