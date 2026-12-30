"""A tiny segmentation network and its TensorFlow Lite int8 conversion.

Needs the ``deep`` extra. The image-level score is read from the segmentation
map, so there is one output and no ordering to get wrong.
"""

from __future__ import annotations

import numpy as np


def build_unet(size: int = 64, width: int = 8):
    import tensorflow as tf
    from tensorflow.keras import layers as L

    def block(x, filters):
        x = L.Conv2D(filters, 3, padding="same", activation="relu")(x)
        return L.Conv2D(filters, 3, padding="same", activation="relu")(x)

    inp = tf.keras.Input((size, size, 1))
    e1 = block(inp, width)
    e2 = block(L.MaxPool2D()(e1), 2 * width)
    b = block(L.MaxPool2D()(e2), 4 * width)
    d2 = block(L.Concatenate()([L.UpSampling2D()(b), e2]), 2 * width)
    d1 = block(L.Concatenate()([L.UpSampling2D()(d2), e1]), width)
    out = L.Conv2D(1, 1, activation="sigmoid")(d1)
    model = tf.keras.Model(inp, out)
    model.compile(tf.keras.optimizers.Adam(3e-3), loss="binary_crossentropy")
    return model


def image_score(probability: np.ndarray, top: int = 40) -> np.ndarray:
    """Mean of the ``top`` most confident pixels of each probability map."""
    flat = probability.reshape(len(probability), -1)
    return np.sort(flat, axis=1)[:, -top:].mean(axis=1)


def to_tflite(model, calibration: np.ndarray, int8: bool) -> bytes:
    """Convert; int8 calibration uses real training images, not random noise."""
    import tempfile

    import tensorflow as tf

    with tempfile.TemporaryDirectory() as folder:
        model.export(folder, verbose=False)
        converter = tf.lite.TFLiteConverter.from_saved_model(folder)
        return _convert(converter, calibration, int8)


def _convert(converter, calibration: np.ndarray, int8: bool) -> bytes:
    import tensorflow as tf

    if int8:
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.representative_dataset = lambda: (
            [img[None, ..., None].astype(np.float32)] for img in calibration
        )
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.int8
        converter.inference_output_type = tf.int8
    return converter.convert()


def run_tflite(model_bytes: bytes, images: np.ndarray) -> np.ndarray:
    """Probability maps ``(n, size, size)``, quantising and dequantising as declared."""
    import tensorflow as tf

    interpreter = tf.lite.Interpreter(model_content=model_bytes)
    interpreter.allocate_tensors()
    (inp,), (out,) = interpreter.get_input_details(), interpreter.get_output_details()
    results = []
    for image in images:
        x = image[None, ..., None].astype(np.float32)
        if inp["dtype"] == np.int8:
            scale, zero = inp["quantization"]
            x = np.clip(np.round(x / scale + zero), -128, 127).astype(np.int8)
        interpreter.set_tensor(inp["index"], x)
        interpreter.invoke()
        y = interpreter.get_tensor(out["index"])
        if out["dtype"] == np.int8:
            scale, zero = out["quantization"]
            y = scale * (y.astype(np.float32) - zero)
        results.append(y[0, ..., 0])
    return np.stack(results)
