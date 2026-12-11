# Hybrid CodeT5 classification

Management of Organizational Data · Endterm II · Group 3

Adilet Torebek (25MD0297) and Galymzhan Beketay (25MD0314)

We ran four classifiers on the same Java function batches using the frozen
CodeT5 V2 checkpoint from [Midterm I](https://github.com/adilettorebekjob-cell/midterm_MoOD_Masters).
The new classifier is a class-weighted 32-unit MLP on 768-dimensional final
decoder EOS embeddings. The fixed fusion mixes the two models' scores. The adaptive
policy switches the batch output to fixed fusion when the classifiers disagree
often enough and enough CodeT5 scores are close to its operating threshold.

## Reproduce on Windows

Repository: [endterm_MoOD_Masters](https://github.com/adilettorebekjob-cell/endterm_MoOD_Masters).

The measured run used Python 3.13.7, PyTorch 2.8.0+cu128 and RTX 5080.
Use the existing Midterm environment or install the pinned packages in
`requirements.txt`. Install the PyTorch build appropriate to your hardware according
to the [PyTorch instructions](https://pytorch.org/get-started/previous-versions/#v280).
CPU extraction is supported, with hardware-specific timing.

From the Endterm folder in PowerShell, set the path to the Midterm checkout
that contains the retained V2 checkpoint. Use Python from the project environment:

```powershell
$midterm = 'C:/path/to/midterm_MoOD_Masters'
python experiment.py --self-check
python extract_embeddings.py --midterm $midterm
python experiment.py --midterm $midterm
```

The first extraction needs `data/{train,valid,test}.jsonl`, `train_v2.py`,
and `results/codet5_v2_20261027_223413/{best.pt,config.json,tokenizer/}` in
the Midterm checkout. The baseline check uses `predictions.jsonl` and
`validation_predictions.jsonl` from the same run. If the base architecture
config is missing from the local Hugging Face cache, fetch it once:

```powershell
python -c "from transformers import T5Config; T5Config.from_pretrained('Salesforce/codet5-base', revision='02cd2d31bb7c6d0e4d91156167b2de044989c733')"
```

The checkpoint is retained with the original Midterm run. It is required for
embedding extraction, while the submission contains the observed scores and
sample-level decisions. The extraction cache can be reused for repeated evaluation.
Reproduction on another machine requires access to the same checkpoint file.

## Data and split provenance

[Java X1 with P3](https://github.com/rmusab/vul-llm-finetune/tree/main/Datasets/with_p3),
`java_k_1_strict_2023_06_30.tar.gz`, SHA-256
`76e1bc8dd360d122b8939569bf57919df4f388d37d3f1762b0088732ba919e58`.
The checked upstream distribution does not display a standalone dataset license.
The Java source remains in the Midterm checkout.

The original Midterm preparation validates binary labels and nonempty code,
quarantines conflicting labels, and removes duplicates by the SHA-256 of
whitespace-normalized code. It preserves source split boundaries with retention
priority test, validation, then train. Endterm retains the same tokenization
and 256-token limit, fits feature scaling and class weights on train, and
chooses new decision rules on validation. Test labels are used for reporting.

| Field | Meaning and use |
| --- | --- |
| `code` | Java function text, the sole model input |
| `target` | Binary label, 0 for safe and 1 for vulnerable |
| `sha256` | Normalized-code fingerprint used for joins and duplicate checks |
| `code_tokens` | Source token list, excluded from model features |
| `idx`, `commit`, `function_name`, `body_hash` | Source provenance fields, excluded from model features |
| `cwe`, `status` | Source annotations, excluded from model features |

## Recorded outputs

The held-out run recorded Macro F1 of 0.5891 for CodeT5, 0.5897 for MLP,
0.6097 for fixed fusion, and 0.6093 for adaptive fusion. The controller
switched 137 times and used fusion in 157 of 286 batches. Compared with
CodeT5, it raised Macro F1 by 2.02 percentage points (3.43% relative).
False alarms decreased from 307 to 153, misses increased from 66 to 81
(22.73%), and measured inference latency increased by 0.14%.

| File | Contents |
| --- | --- |
| [metrics.json](results/metrics.json) | Held-out metrics, disagreement counts, baseline replay, timing and split audit |
| [policy.json](results/policy.json) | Validation-selected thresholds, weight, gate and versioned input hashes |
| [adaptation_events.json](results/adaptation_events.json) | Automatic transitions and outcomes scored after the routing decision |
| [batch_routes.csv](results/batch_routes.csv) | Signals and chosen route for every held-out batch |
| [split_manifest.csv](results/split_manifest.csv) | SHA-256 sample identifiers for train, validation and test |
| [test_predictions.csv](results/test_predictions.csv) | Per-sample scores and decisions from the four variants |
| [heldout_comparison.png](results/heldout_comparison.png) | Macro F1 and missed vulnerabilities |
| [Endterm report](output/pdf/Endterm_Group3_Report.pdf) | Research hypothesis, experiment, interpretation and references |

Inference timing combines measured warmed-up stages. CodeT5 timing includes
tokenization, device transfers and forward passes. Both fusion variants need
both scores, so adaptive routing changes decisions while retaining the shared
backbone and MLP cost. The test partition was already evaluated in Midterm I.
The initial Endterm diagnostic also replayed it and exposed a zero confidence
cutoff. The final validation search requires both signals to affect routing.
The repeated test replay is exploratory. The MLP reached its 40-iteration
cap without convergence.
