"""Evaluate the four Endterm classifiers on the same held-out samples."""

import argparse
import csv
import json
import platform
import time
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn
from sklearn.metrics import average_precision_score, roc_curve
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

from extract_embeddings import file_hash, read_rows

SEED = 42
FUSION_WEIGHTS = np.arange(1, 10) / 10
GATE_QUANTILES = (0.2, 0.4, 0.6, 0.8)
CONFIDENCE_WIDTHS = (0.02, 0.05, 0.10)
SPLITS = ("train", "valid", "test")


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows, columns):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def score(y, predictions):
    tp = int(np.count_nonzero((y == 1) & predictions))
    tn = int(np.count_nonzero((y == 0) & ~predictions))
    fp = int(np.count_nonzero((y == 0) & predictions))
    fn = int(np.count_nonzero((y == 1) & ~predictions))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return dict(
        accuracy=(tp + tn) / len(y), precision=precision, recall=recall,
        macro_f1=tp / max(2 * tp + fp + fn, 1) + tn / max(2 * tn + fp + fn, 1),
        tp=tp, tn=tn, fp=fp, fn=fn,
    )


def select_threshold(y, p):
    fpr, tpr, thresholds = roc_curve(y, p, drop_intermediate=False)
    negatives = np.count_nonzero(y == 0)
    positives = len(y) - negatives
    fp = np.rint(fpr * negatives)
    tp = np.rint(tpr * positives)
    fn = positives - tp
    tn = negatives - fp
    scores = tp / (2 * tp + fp + fn) + tn / (2 * tn + fp + fn)
    thresholds[0] = np.nextafter(float(np.max(p)), np.inf)
    return float(thresholds[np.argmax(scores)]), float(np.max(scores))


def batches(length, size):
    return [slice(start, min(start + size, length)) for start in range(0, length, size)]


def signals(base, new, base_threshold, new_threshold, width, parts):
    disagreement = (base >= base_threshold) != (new >= new_threshold)
    near_threshold = np.abs(base - base_threshold) <= width
    return [
        (float(disagreement[part].mean()), float(near_threshold[part].mean()))
        for part in parts
    ]


def route(base, fused, batch_signals, parts, gate):
    predictions = base.copy()
    events = []
    routes = []
    previous = "CodeT5"
    for number, (part, (disagreement, low_confidence)) in enumerate(zip(parts, batch_signals), 1):
        trigger = (disagreement >= gate["disagreement_min"]
                   and low_confidence >= gate["low_confidence_min"])
        state = "Fixed fusion" if trigger else "CodeT5"
        if trigger:
            predictions[part] = fused[part]
        routes.append(state)
        if state != previous:
            events.append(dict(
                batch=number, start=part.start, stop=part.stop,
                disagreement=disagreement, low_confidence=low_confidence,
                trigger_met=trigger, previous_state=previous,
                action=f"Select {state}", new_state=state,
                changed_predictions=int(np.count_nonzero(base[part] != fused[part])),
            ))
        previous = state
    return predictions, routes, events


def select_gate(y, base, new, base_threshold, new_threshold, fixed, parts):
    base_labels = base >= base_threshold
    candidates = []
    for width in CONFIDENCE_WIDTHS:
        measured = signals(base, new, base_threshold, new_threshold, width, parts)
        disagreement, low_confidence = np.array(measured).T
        for d in np.unique(np.quantile(disagreement, GATE_QUANTILES)):
            for c in np.unique(np.quantile(low_confidence, GATE_QUANTILES)):
                if d <= 0 or c <= 0 or not np.any((disagreement >= d) & (low_confidence < c)):
                    continue
                gate = dict(width=width, disagreement_min=float(d), low_confidence_min=float(c))
                predicted, routes, _ = route(base_labels, fixed, measured, parts, gate)
                fusion_count = routes.count("Fixed fusion")
                if 0 < fusion_count < len(parts) and np.any(predicted != base_labels):
                    candidates.append((score(y, predicted)["macro_f1"], -fusion_count, gate))
    if not candidates:
        raise ValueError("No validation gate uses both signals, both routes and changes a prediction")
    return max(candidates, key=lambda candidate: candidate[:2])[2]


def audit_sources(root, cache):
    data = {}
    split_rows = {}
    info = {}
    for split in SPLITS:
        path = root / "data" / f"{split}.jsonl"
        rows = read_rows(path)
        split_rows[split] = rows
        with np.load(cache / f"{split}.npz") as source:
            data[split] = {name: source[name] for name in source.files}
        values = data[split]
        meta = json.loads(values["metadata"].item())
        info[split] = meta
        labels = np.array([row["target"] for row in rows])
        ids = np.array([row["sha256"] for row in rows])
        if (meta["limit"] or meta["split"] != split or meta["dataset_sha256"] != file_hash(path)
                or not np.array_equal(ids, values["ids"]) or not np.array_equal(labels, values["y"])
                or set(labels) != {0, 1} or len(set(ids)) != len(ids)
                or values["x"].shape[0] != len(ids) or not np.isfinite(values["x"]).all()
                or values["p"].shape != labels.shape or not np.all((0 <= values["p"]) & (values["p"] <= 1))):
            raise ValueError(f"Invalid or stale cache for {split}")
    metadata_fields = ("checkpoint_sha256", "batch_size", "device", "gpu",
                       "baseline_threshold", "model_revision", "max_length")
    if any(len({meta[key] for meta in info.values()}) != 1 for key in metadata_fields):
        raise ValueError("Split caches come from different extraction configurations")

    audit = {}
    for left, right in combinations(SPLITS, 2):
        ids = set(data[left]["ids"]) & set(data[right]["ids"])
        commits = [{row["commit"] for row in split_rows[s] if row.get("commit")} for s in (left, right)]
        audit[f"{left}_{right}"] = dict(shared_normalized_hashes=len(ids),
                                       shared_commit_ids=len(commits[0] & commits[1]))
        if ids:
            raise ValueError(f"Duplicate IDs across {left} and {right}")
    return data, info, audit


def baseline_parity(root, run, split, observed, batch_size):
    file = "validation_predictions.jsonl" if split == "valid" else "predictions.jsonl"
    rows = read_rows(root / "results" / run / file)
    recorded = {row["sha256"]: row for row in rows}
    if len(recorded) != len(rows) or set(recorded) != set(observed["ids"]):
        raise ValueError(f"Saved {split} predictions refer to different records")
    expected = np.array([recorded[key]["probability"] for key in observed["ids"]])
    errors = np.abs(expected - observed["p"])
    threshold = json.loads(observed["metadata"].item())["baseline_threshold"]
    return dict(samples=len(expected), max_probability_difference=float(errors.max()),
                mean_probability_difference=float(errors.mean()),
                label_disagreements=int(np.count_nonzero(
                    (expected >= threshold) != (observed["p"] >= threshold)
                )), replay_batch_size=batch_size)


def chart(destination, metrics):
    names = list(metrics)
    figure, axes = plt.subplots(1, 2, figsize=(10.2, 3.2), layout="constrained")
    for axis, key, label, color in zip(
        axes, ("macro_f1", "fn"), ("Macro F1", "Missed vulnerabilities"), ("#285581", "#875030")
    ):
        values = [metrics[name][key] for name in names]
        bars = axis.barh(names, values, color=color)
        axis.invert_yaxis()
        axis.set_xlabel(label)
        axis.set_xlim(0, 1 if key == "macro_f1" else max(values) * 1.2 + 1)
        axis.bar_label(bars, fmt="%.3f" if key == "macro_f1" else "%d", padding=4)
    figure.suptitle("Held-out comparison on identical Java samples")
    figure.savefig(destination, dpi=200)
    plt.close(figure)


@threadpool_limits.wrap(limits=1)
def evaluate(args):
    data, info, audit = audit_sources(args.midterm, args.cache)
    train, valid, test = (data[key] for key in SPLITS)
    batch_size = info["train"]["batch_size"]
    base_threshold = info["train"]["baseline_threshold"]
    scaler = StandardScaler().fit(train["x"])
    model = MLPClassifier(hidden_layer_sizes=(32,), solver="adam", alpha=0.01,
                          max_iter=40, random_state=SEED)
    model.fit(scaler.transform(train["x"]), train["y"],
              sample_weight=compute_sample_weight("balanced", train["y"]))
    valid_new = model.predict_proba(scaler.transform(valid["x"]))[:, 1].astype(np.float64)
    valid_base = valid["p"].astype(np.float64)
    new_threshold, _ = select_threshold(valid["y"], valid_new)

    options = []
    for weight in FUSION_WEIGHTS:
        fused = weight * valid_base + (1 - weight) * valid_new
        threshold, macro_f1 = select_threshold(valid["y"], fused)
        options.append((macro_f1, float(weight), threshold))
    _, weight, fused_threshold = max(options)
    valid_fixed = weight * valid_base + (1 - weight) * valid_new >= fused_threshold
    valid_parts = batches(len(valid_base), batch_size)
    gate = select_gate(valid["y"], valid_base, valid_new, base_threshold,
                       new_threshold, valid_fixed, valid_parts)

    # All policy parameters are fixed before test inference and scoring.
    config = dict(seed=SEED, baseline_threshold=base_threshold, mlp_threshold=new_threshold,
                  fusion_threshold=fused_threshold, codet5_weight=weight, gate=gate,
                  mlp_iterations=int(model.n_iter_), mlp=model.get_params(),
                  gate_width_candidates=CONFIDENCE_WIDTHS, gate_quantiles=GATE_QUANTILES,
                  fusion_weights=FUSION_WEIGHTS.tolist(),
                  python=platform.python_version(), numpy=np.__version__, sklearn=sklearn.__version__,
                  data=info)
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "policy.json", config)
    parts = batches(len(test["p"]), batch_size)
    base = test["p"].astype(np.float64)
    model.predict_proba(scaler.transform(test["x"][parts[0]]))
    new_batches = []
    head_times = []
    for part in parts:
        start = time.perf_counter()
        new_batches.append(model.predict_proba(scaler.transform(test["x"][part]))[:, 1])
        head_times.append(time.perf_counter() - start)
    new = np.concatenate(new_batches).astype(np.float64)
    fused = weight * base + (1 - weight) * new
    base_pred = base >= base_threshold
    new_pred = new >= new_threshold
    fixed_pred = fused >= fused_threshold
    start = time.perf_counter()
    measured = signals(base, new, base_threshold, new_threshold, gate["width"], parts)
    adapted, routes, events = route(base_pred, fixed_pred, measured, parts, gate)
    routing_seconds = time.perf_counter() - start
    adaptive_score = np.concatenate([fused[part] if state == "Fixed fusion" else base[part]
                                     for part, state in zip(parts, routes)])
    predictions = [base_pred, new_pred, fixed_pred, adapted]
    elapsed = sum(test["batch_seconds"])
    added = sum(head_times)
    metrics = {}
    for name, predicted, probability, seconds in zip(
        ("CodeT5", "MLP", "Fixed fusion", "Adaptive fusion"), predictions,
        (base, new, fused, adaptive_score),
        (elapsed, elapsed + added, elapsed + added, elapsed + added + routing_seconds)
    ):
        metrics[name] = score(test["y"], predicted)
        metrics[name]["average_precision"] = float(average_precision_score(test["y"], probability))
        metrics[name]["ms_per_sample"] = float(seconds * 1000 / len(test["y"]))

    for event in events:
        part = slice(event["start"], event["stop"])
        event["outcome"] = score(test["y"][part], adapted[part])
    disagreements = base_pred != new_pred
    summary = dict(
        metrics=metrics, adaptation_events=len(events), batches=len(parts),
        fusion_batches=routes.count("Fixed fusion"), disagreement_samples=int(disagreements.sum()),
        disagreement_base_correct=int((disagreements & (base_pred == test["y"])).sum()),
        disagreement_mlp_correct=int((disagreements & (new_pred == test["y"])).sum()),
        adaptive_changed_vs_baseline=int(np.count_nonzero(adapted != base_pred)),
        adaptive_changed_vs_fixed=int(np.count_nonzero(adapted != fixed_pred)),
        macro_f1_delta_vs_baseline_pp=100 * (metrics["Adaptive fusion"]["macro_f1"] - metrics["CodeT5"]["macro_f1"]),
        macro_f1_delta_vs_fixed_pp=100 * (metrics["Adaptive fusion"]["macro_f1"] - metrics["Fixed fusion"]["macro_f1"]),
        split_counts={key: dict(rows=len(split["y"]), positive=int(split["y"].sum()))
                      for key, split in data.items()},
        audit=audit, baseline_reproduction={split: baseline_parity(
            args.midterm, args.run, split, data[split], batch_size) for split in ("valid", "test")},
        timing=dict(codet5_total_seconds=float(elapsed), cpu_mlp_total_seconds=added,
                    routing_total_seconds=routing_seconds,
                    codet5_batch_p95_ms=float(np.quantile(test["batch_seconds"], 0.95) * 1000)),
    )
    write_json(args.output / "metrics.json", summary)
    write_json(args.output / "adaptation_events.json", events)
    columns = ("batch", "start", "stop", "disagreement", "low_confidence", "route")
    write_csv(args.output / "batch_routes.csv", (
        dict(batch=i, start=part.start, stop=part.stop, disagreement=d,
             low_confidence=c, route=state)
        for i, (part, (d, c), state) in enumerate(zip(parts, measured, routes), 1)
    ), columns)
    write_csv(args.output / "split_manifest.csv", (
        dict(split=key, sha256=sample) for key, split in data.items() for sample in split["ids"]
    ), ("split", "sha256"))
    write_csv(args.output / "test_predictions.csv", (
        dict(sha256=sample, target=int(y), codet5_probability=float(p), mlp_probability=float(q),
             codet5=int(a), mlp=int(b), fixed=int(c), adaptive=int(d))
        for sample, y, p, q, a, b, c, d in zip(test["ids"], test["y"], base, new, *predictions)
    ), ("sha256", "target", "codet5_probability", "mlp_probability", "codet5",
        "mlp", "fixed", "adaptive"))
    chart(args.output / "heldout_comparison.png", metrics)
    print(json.dumps(summary, indent=2))


def self_check():
    y = np.array([0, 1, 1, 0])
    p = np.array([0.1, 0.9, 0.8, 0.2])
    threshold, result = select_threshold(y, p)
    assert result == 1 and np.array_equal(p >= threshold, y)
    base = np.array([False, False, False, True])
    fused = np.array([True, True, True, True])
    actual, states, events = route(
        base, fused, [(0.8, 0.7), (0.8, 0.0)], batches(4, 2),
        {"disagreement_min": 0.5, "low_confidence_min": 0.5},
    )
    assert actual.tolist() == [True, True, False, True]
    assert states == ["Fixed fusion", "CodeT5"] and len(events) == 2
    print("Threshold selection and both routing transitions passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--midterm", type=Path)
    parser.add_argument("--run", default="codet5_v2_20261027_223413")
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if args.self_check:
        self_check()
    elif args.midterm:
        evaluate(args)
    else:
        parser.error("--midterm is required for evaluation")
