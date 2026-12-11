"""Replay the Midterm checkpoint locally and cache frozen embeddings."""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer


def file_hash(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def read_rows(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--midterm", type=Path, required=True)
    parser.add_argument("--run", default="codet5_v2_20261027_223413")
    parser.add_argument("--output", type=Path, default=Path("cache"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, default=0, help="Smoke test only")
    args = parser.parse_args()
    if args.batch_size < 1 or args.limit < 0:
        parser.error("batch size must be positive and limit nonnegative")

    root = args.midterm.resolve()
    run = root / "results" / args.run
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = run / "best.pt"
    checkpoint_hash = file_hash(checkpoint)
    sys.path.insert(0, str(root))
    from train_v2 import CodeT5Classifier

    args.output.mkdir(parents=True, exist_ok=True)
    # The complete state dict supplies weights; the cached base config supplies architecture.
    from transformers import T5Config, T5Model
    base_config = T5Config.from_pretrained(
        config["model"], revision=config["model_revision"], local_files_only=True
    )
    from unittest.mock import patch
    with patch.object(T5Model, "from_pretrained", return_value=T5Model(base_config)):
        model = CodeT5Classifier(config["model"])
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(run / "tokenizer", local_files_only=True)
    features = []
    model.head.register_forward_pre_hook(
        lambda _module, values: features.append(values[0].cpu().numpy())
    )
    if device == "cuda":
        gpu = torch.cuda.get_device_name()
    else:
        gpu = None

    for split in ("train", "valid", "test"):
        path = root / "data" / f"{split}.jsonl"
        rows = read_rows(path)
        if args.limit:
            rows = rows[:args.limit]
        features.clear()
        probabilities = []
        elapsed = []

        def predict(batch):
            encoded = tokenizer(
                [row["code"] for row in batch], padding="max_length", truncation=True,
                max_length=config["max_length"], return_tensors="pt"
            )
            logits = model(encoded["input_ids"].to(device), encoded["attention_mask"].to(device))
            return logits.softmax(-1)[:, 1].cpu().numpy()

        predict(rows[:args.batch_size])
        features.clear()
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start:start + args.batch_size]
            tick = time.perf_counter()
            probabilities.append(predict(batch))
            elapsed.append(time.perf_counter() - tick)
            if start % (args.batch_size * 100) == 0:
                print(f"{split}: {start + len(batch)}/{len(rows)} on {device}", flush=True)

        destination = args.output / f"{split}.npz"
        temp = destination.with_suffix(".tmp.npz")
        np.savez(
            temp, x=np.concatenate(features), p=np.concatenate(probabilities),
            y=[row["target"] for row in rows], ids=[row["sha256"] for row in rows],
            batch_seconds=elapsed,
            metadata=json.dumps(dict(
                split=split, dataset_sha256=file_hash(path), checkpoint_sha256=checkpoint_hash,
                device=device, gpu=gpu, torch=torch.__version__, limit=args.limit,
                batch_size=args.batch_size, max_length=config["max_length"],
                baseline_threshold=config["threshold"], model_revision=config["model_revision"],
            )),
        )
        os.replace(temp, destination)
        print(f"Saved {destination}", flush=True)


if __name__ == "__main__":
    main()
