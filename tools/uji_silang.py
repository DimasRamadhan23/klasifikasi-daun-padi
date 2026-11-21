"""Uji silang: hitung prediksi model Keras untuk beberapa foto, dengan kode yang SAMA
PERSIS dengan notebook (load_img + preprocess_input + gradcam), lalu bandingkan angkanya
dengan yang tampil di halaman Deteksi website.

Pemakaian:
    python tools/uji_silang.py foto1.jpg foto2.png ...
    # opsional:
    #   --model   model_final/resnet50_daun_padi.keras   (bawaan)
    #   --classes model_final/class_names.json           (bawaan)
    #   --json hasil.json   simpan probabilitas + Grad-CAM untuk dibandingkan otomatis
"""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402
from tensorflow.keras.applications.resnet50 import preprocess_input  # noqa: E402

IMG_SIZE = 224
LAST_CONV = "conv5_block3_out"
HEAD = ["gap", "dropout_1", "dense_relu", "dropout_2", "output_softmax"]


# ---- disalin dari notebook (sel "Preprocessing dan Augmentasi Data") --------------------
def load_img(path, label):
    img = tf.io.read_file(path)
    img = tf.io.decode_image(img, channels=3, expand_animations=False)
    img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE))
    img.set_shape((IMG_SIZE, IMG_SIZE, 3))
    return img, label


# ---- disalin dari notebook (sel "Visualisasi Grad-CAM") ---------------------------------
def make_gradcam(model):
    base = model.get_layer("resnet50")
    conv_model = tf.keras.Model(base.input, base.get_layer(LAST_CONV).output)
    head_layers = [model.get_layer(n) for n in HEAD]

    def gradcam(img_batch, class_index=None):
        with tf.GradientTape() as tape:
            conv_out = conv_model(img_batch, training=False)
            tape.watch(conv_out)
            x = conv_out
            for layer in head_layers:
                x = layer(x, training=False)
            preds = x
            if class_index is None:
                class_index = int(tf.argmax(preds[0]))
            score = preds[:, class_index]
        grads = tape.gradient(score, conv_out)
        weights = tf.reduce_mean(grads, axis=(1, 2))
        cam = tf.reduce_sum(conv_out * weights[:, None, None, :], axis=-1)[0]
        cam = tf.nn.relu(cam)
        cam = cam / (tf.reduce_max(cam) + 1e-8)
        cam = tf.image.resize(cam[..., None], (IMG_SIZE, IMG_SIZE))[..., 0].numpy()
        return cam, class_index, preds.numpy()[0]

    return gradcam


def load_one(path):
    """Preprocessing identik dengan pipeline pelatihan."""
    img, _ = load_img(path, 0)
    img = img.numpy()
    arr = preprocess_input(img.copy())[None, ...]
    return np.clip(np.round(img), 0, 255).astype("uint8"), arr


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("foto", nargs="+", help="file JPG/PNG yang akan diuji")
    ap.add_argument("--model", default="model_final/resnet50_daun_padi.keras")
    ap.add_argument("--classes", default="model_final/class_names.json")
    ap.add_argument("--json", help="simpan hasil (probabilitas + Grad-CAM) ke file JSON")
    args = ap.parse_args()

    class_names = json.loads(Path(args.classes).read_text())
    model = tf.keras.models.load_model(args.model, compile=False)
    gradcam = make_gradcam(model)

    hasil = []
    for path in args.foto:
        _, arr = load_one(path)
        cam, idx, probs = gradcam(arr)
        # Puncak heatmap (x, y) pada citra 224x224, untuk dicocokkan dengan area merah di website.
        y, x = np.unravel_index(int(np.argmax(cam)), cam.shape)
        hasil.append({"file": Path(path).name, "prediksi": class_names[idx],
                      "probabilitas": {c: float(p) for c, p in zip(class_names, probs)},
                      "puncak_gradcam_xy": [int(x), int(y)], "gradcam": cam.round(5).tolist()})

        print(f"\n{Path(path).name}")
        print(f"  Prediksi : {class_names[idx]} ({probs[idx] * 100:.1f}%)")
        for c, p in sorted(zip(class_names, probs), key=lambda t: -t[1]):
            print(f"    {c:8s} {p * 100:6.1f}%   (presisi penuh {p:.6f})")
        print(f"  Puncak Grad-CAM: x={x}, y={y} pada citra 224x224")

    if args.json:
        Path(args.json).write_text(json.dumps(hasil))
        print(f"\nHasil lengkap disimpan di {args.json}")


if __name__ == "__main__":
    main()
