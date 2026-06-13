import os
import sys
import numpy as np
import tensorflow as tf
from PIL import Image, ImageFilter
import csv

# ── Must match model_trainer.py exactly ───────────────────────────────────────
CHARACTERS   = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
BLANK_INDEX  = 0
IMG_HEIGHT   = 100
IMG_WIDTH    = 200
MAX_TEXT_LEN = 6

# Index → character  (0 = CTC blank, 1-36 = alphanumeric chars)
NUM_TO_CHAR = {i + 1: c for i, c in enumerate(CHARACTERS)}


class PredictionPipeline:
    def __init__(self):
        self.infer_model_path = os.path.join("artifacts", "model_infer.keras")
        self._model = None

    # ── Lazy model loader (cached after first call) ───────────────────────────
    def _get_model(self):
        if self._model is None:
            if not os.path.exists(self.infer_model_path):
                raise FileNotFoundError(
                    f"Model not found at {self.infer_model_path}. "
                    "Run model_trainer.py first."
                )
            print("Loading inference model…")
            self._model = tf.keras.models.load_model(
                self.infer_model_path, compile=False
            )
        return self._model

    # ── Image preprocessing ───────────────────────────────────────────────────
    @staticmethod
    def preprocess(image_path: str) -> np.ndarray:
       img = Image.open(image_path).convert("L")
       # NO median filter — training data didn't have it
       img = img.resize((200, 100), Image.BILINEAR)  # W=200, H=100
       arr = np.array(img, dtype=np.float32) / 255.0
       return arr[np.newaxis, :, :, np.newaxis]   # (1, 100, 200, 1)

    # ── Greedy CTC decode ─────────────────────────────────────────────────────
    @staticmethod
    def _greedy_decode(logits: np.ndarray) -> str:
        """logits: (timesteps, num_classes)"""
        best  = np.argmax(logits, axis=-1)
        chars, prev = [], None
        for idx in best:
            if idx != prev:
                if idx != BLANK_INDEX:
                    chars.append(idx)
                prev = idx
        return "".join(NUM_TO_CHAR.get(i, "") for i in chars)

    # ── Beam-search CTC decode (higher accuracy) ──────────────────────────────
    @staticmethod
    def _beam_decode(logits: np.ndarray, beam_width: int = 10) -> str:
        """logits: (timesteps, num_classes)"""
        # tf expects (time, batch, classes)
        log_probs = np.log(logits + 1e-8)          # (T, C)
        log_probs = log_probs[:, np.newaxis, :]     # (T, 1, C)  <-- fix: batch axis in middle
        seq_len   = np.array([logits.shape[0]], dtype=np.int32)  # [T]

        decoded, _ = tf.nn.ctc_beam_search_decoder(
          inputs          = tf.constant(log_probs, dtype=tf.float32),
          sequence_length = tf.constant(seq_len),
          beam_width      = beam_width,
          top_paths       = 1,
        )
        indices = decoded[0].values.numpy()
        return "".join(NUM_TO_CHAR.get(int(i) + 1, "") for i in indices)
    # ── Single image prediction ───────────────────────────────────────────────
    def predict(self, image_path: str, use_beam: bool = True) -> str:
        model  = self._get_model()
        tensor = self.preprocess(image_path)
        logits = model.predict(tensor, verbose=0)[0]   # (T, C)
        return self._beam_decode(logits) if use_beam else self._greedy_decode(logits)

    # ── Batch prediction → submission CSV ────────────────────────────────────
    def predict_batch(self, image_dir: str, output_csv: str, use_beam: bool = True):
        model = self._get_model()

        files = sorted(
            [f for f in os.listdir(image_dir) if f.lower().endswith(".png")],
            key=lambda f: int(f.split("-")[1].split(".")[0]),
        )

        results = []
        BATCH   = 64
        print(f"Predicting {len(files)} images…")

        for start in range(0, len(files), BATCH):
            batch_files = files[start:start + BATCH]
            imgs = np.concatenate(
                [self.preprocess(os.path.join(image_dir, f)) for f in batch_files],
                axis=0,
            )
            preds = model.predict(imgs, verbose=0)   # (B, T, C)

            for fname, logits in zip(batch_files, preds):
                text = self._beam_decode(logits) if use_beam else self._greedy_decode(logits)
                results.append((fname, text))
                print(f"  {fname}  →  {text}")

        with open(output_csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["image", "prediction"])
            writer.writerows(results)

        print(f"\nSubmission CSV saved → {output_csv}")


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--mode",      choices=["single", "batch"], default="single")
    parser.add_argument("--image",     help="Path to a single test image (single mode)")
    parser.add_argument("--image_dir", help="Folder of test .png files (batch mode)")
    parser.add_argument("--output",    default="submission.csv", help="Output CSV path")
    parser.add_argument("--greedy",    action="store_true",      help="Use greedy decode instead of beam search")
    args = parser.parse_args()

    pipeline = PredictionPipeline()

    if args.mode == "single":
        if not args.image:
            parser.error("--image is required in single mode")
        result = pipeline.predict(args.image, use_beam=not args.greedy)
        print(f"\n{'='*50}\nImage : {args.image}\nResult: {result}\n{'='*50}")

    elif args.mode == "batch":
        if not args.image_dir:
            parser.error("--image_dir is required in batch mode")
        pipeline.predict_batch(
            image_dir  = args.image_dir,
            output_csv = args.output,
            use_beam   = not args.greedy,
        )