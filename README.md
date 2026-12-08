# Customer Message Triage

A bank receives customer messages that have to reach the right team. Which ones can be routed
automatically, and which should go to a person? This project compares three kinds of text model,
decides when to hand a message over, and checks where that decision fails.

## Headline results

Test set of 3,080 messages, 77 intents, evaluated once. The hand-off threshold was fixed on
validation, aiming at 96% accuracy to leave a margin over a 95% requirement.

| Model | Accuracy | Routed automatically | Accuracy of routed |
|---|---|---|---|
| TF-IDF + logistic regression (benchmark) | 91.1% | 88.1% | 95.6% |
| **Fine-tuned DistilRoBERTa** | **92.9%** | **93.4%** | **96.0%** |

- The transformer cut the messages needing a person from about **12% to 7%**.
- A **2-billion-parameter LLM** without fine-tuning was far behind (validation: 78% accuracy even
  with similar examples in its prompt).
- **Confidence thresholds are a weak guard against new topics**: 47% to 64% of messages on topics
  hidden from training were still routed.

![Accuracy as more messages are routed](reports/figures/accuracy_by_share.png)

## Data

[BANKING77](https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data) by
PolyAI, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): short English
messages to an online bank. Casanueva, Temcinas, Gerz, Henderson and Vulic (2020),
[Efficient Intent Detection with Dual Sentence Encoders](https://arxiv.org/abs/2003.04807).
The data is not stored here; a script downloads it and verifies checksums.

Checks found 25 test messages that also appear in training (removing them changes scores by less
than 0.1 points) and one text with two labels, which was removed
([details](docs/02_data_findings.md)).

## Method

```mermaid
flowchart LR
    A[Download and checksum] --> B[Split: train and<br/>validation]
    B --> C[Benchmark, transformer,<br/>local LLM]
    C --> D[Calibration and<br/>hand-off threshold]
    D --> E[Hidden-topic test]
    E --> F[One test-set evaluation]
```

- **Splits:** validation is a fifth of the publisher's training file, with near-identical
  messages kept on one side. The publisher's test file was used once.
- **Benchmark:** word and character TF-IDF with logistic regression; settings chosen by
  cross-validation inside the training part.
- **Transformer:** `distilroberta-base`, fine-tuned with common settings that were not searched;
  three seeds.
- **LLM:** `Qwen3.5-2B`, restricted to answering with one of the 77 intent names, without
  examples and with the 10 most similar training messages.
- **Hand-off:** route only above a confidence threshold.

## Results on validation

| Model | Accuracy | Routed at 95% accuracy | Time per message |
|---|---|---|---|
| TF-IDF + logistic regression | 91.3% | 90.5% | about 1 ms (CPU) |
| DistilRoBERTa | 92.8% | 96.1% | about 6 ms (GPU), 20 ms (CPU) |
| Qwen3.5-2B, no examples | 52.6% | 11.7% | about 370 ms (GPU) |
| Qwen3.5-2B, 10 similar examples | 78.3% | 53.6% | about 480 ms (GPU) |

Routed shares here are optimistic, because each threshold was picked on the same messages. Times
are from one laptop with an RTX 4060 (8 GB); the LLM ran without its faster kernels.

## What else was learned

Full log in [model results](docs/03_model_results.md).

- **The LLM did not use its examples well.** The right intent was among them 96% of the time;
  taking their most common label, with no LLM, scores 81%.
- **A threshold that aims at exactly 95% misses it about half the time** on new messages, so a
  margin is needed.
- **Calibration** mattered for the benchmark (error 0.118 to 0.020) and little for the
  transformer, which was already close.
- Mistakes cluster in intents with similar meaning, such as failed and reverted top-ups.

## Where it fails

With 11 intents hidden from training, many of their messages still get high confidence:

![Confidence on seen and hidden intents](reports/figures/unfamiliar.png)

| Average of three rounds | Benchmark | Transformer |
|---|---|---|
| Familiar messages routed | 90.9% | 96.4% |
| Unfamiliar messages routed anyway | 47% | 64% |

Both models separate the two groups about equally well (AUROC 0.86 and 0.85); the transformer
lets more through because its threshold is looser. Real use would need a separate check for new
topics and regular human review of routed messages.

## Run it

Python 3.12 is required. The transformer and LLM steps were run on an NVIDIA GPU.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[dev,neural]"
python scripts/check_env.py
pytest
```

```powershell
python scripts/prepare_data.py     # download and check the data
python scripts/run_eda.py          # validation split and figures
python scripts/run_baseline.py     # TF-IDF benchmark (a few minutes)
python scripts/run_transformer.py  # downloads the model, trains three times
python scripts/run_llm.py          # downloads 4.6 GB; about 35 minutes
python scripts/run_calibration.py  # temperature scaling and threshold check
python scripts/run_unfamiliar.py   # retrain with hidden intents (about 5 minutes)
python scripts/run_test.py         # test file, once
```

`requirements-lock.txt` lists package versions from a clean install
(`pip install -r requirements-lock.txt`, then `pip install -e . --no-deps`). GPU training is not
exactly repeatable, so the last digits of results may differ.

## Repository

| Path | Content |
|---|---|
| `src/triage/` | Data checks, split, models, metrics, calibration |
| `scripts/` | One script per stage |
| `tests/` | Tests, mostly on made-up data with known answers |
| `configs/config.yaml` | Seed, data and model versions, settings |
| `docs/` | [Plan](docs/01_project_plan.md), [data](docs/02_data_findings.md), [results](docs/03_model_results.md) |
| `reports/` | Result files (JSON) and figures |

## Limitations

- A well-known benchmark of short, clean, English messages; real inboxes are messier.
- Test and training data come from the same collection, with no dates, so drift is untested.
- Published work reports some labelling errors in BANKING77; labels were not reviewed here.
- The LLM may have seen this public data in its own training.
- One model of each kind, and one prompt wording for the LLM; a larger model, a tuned prompt or
  fine-tuning was not tried.
- Hidden banking intents only imitate new topics.
- The 95% requirement is an assumption; no costs of wrong routing were modelled.
- No deployment or monitoring was built.

## Licence

Code and documentation: MIT (see [LICENSE](LICENSE)). Data: CC BY 4.0, as above. The pretrained
models are not included; their pages list Apache 2.0.
