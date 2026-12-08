# Model results

Results are on the **validation** set (2,000 messages) except the last section, which reports
the one-time run on the test file.

## Benchmark: TF-IDF with logistic regression

Numbers: `reports/baseline.json`. Six settings were compared by five-fold cross-validation inside
the training part (macro-F1). Words alone reached 0.82 to 0.87; adding character n-grams reached
0.87 to 0.89. Chosen: words and characters, C = 10.

| Measure | Value |
|---|---|
| Accuracy | 91.3% (95% interval 90.1% to 92.6%) |
| Macro-F1 | 0.909 |
| Routed automatically at 95% accuracy | 90.5% of messages |
| Calibration error | 0.118 |
| Mean confidence | 79.5% |
| Time per message, one at a time on the laptop CPU | about 1 ms |

- **The benchmark is strong**: it could already route about nine messages in ten at the target.
- **It is under-confident**: average confidence is 80% while accuracy is 91%. The ranking of
  messages is what matters for routing, but the scores should not be read as probabilities.
- **The routed share is optimistic**: the threshold was picked on the same messages it is
  measured on. It will be checked on the test file with the threshold fixed.
- Common mistakes are between intents with similar meaning, such as reverted against failed
  top-ups, and card arrival against delivery estimate.

## Fine-tuned transformer: DistilRoBERTa

Numbers: `reports/transformer.json`. `distilbert/distilroberta-base` (82 million parameters),
fine-tuned for 5 epochs with common settings fixed before seeing any validation score. Trained
with three seeds; the first is carried forward.

| Measure | Benchmark | Transformer (seed 42) |
|---|---|---|
| Accuracy | 91.3% | 92.8% (three seeds: 92.7% to 92.9%) |
| Macro-F1 | 0.909 | 0.925 |
| Routed automatically at 95% accuracy | 90.5% | 96.1% (three seeds: 95.5% to 96.1%) |
| Calibration error | 0.118 | 0.024 |
| Time per message, one at a time | about 1 ms (CPU) | about 6 ms (GPU), 20 ms (CPU) |
| Training | seconds | about 1.5 minutes on an RTX 4060 laptop GPU |

- **Accuracy gain: 1.45 points** (95% interval 0.35 to 2.50, same messages resampled).
- **The routing gain is larger**: 5.6 points more messages at the target, so the share sent to a
  person falls from 9.5% to about 4%. Both shares are optimistic, because each threshold was
  picked on these messages. No interval was computed for this difference.
- Confidence is much closer to accuracy than the benchmark's.
- Many of the same intent pairs are still confused, such as reverted against failed top-ups.
- The comparison is not perfectly even: six benchmark settings were tried by cross-validation,
  while the transformer's settings were not searched.

## Local LLM: Qwen3.5-2B

Numbers: `reports/llm.json`. Not trained on this data. It may only answer with one of the 77
intent names, and its probability for that name is the confidence. One prompt wording per style,
written before seeing results and not tuned. Examples are the 10 most similar training messages
by character TF-IDF.

| Measure | No examples | 10 similar examples | Transformer |
|---|---|---|---|
| Accuracy | 52.6% | 78.3% | 92.8% |
| Macro-F1 | 0.517 | 0.780 | 0.925 |
| Routed automatically at 95% accuracy | 11.7% | 53.6% | 96.1% |
| Calibration error | 0.156 | 0.052 | 0.024 |
| Time per message on the GPU | about 370 ms | about 480 ms | about 6 ms |

- **The LLM is far behind both trained models**: 14.5 points below the transformer even with
  examples (95% interval 12.9 to 16.2).
- **It did not make good use of the examples.** The correct intent was among the 10 examples for
  95.8% of messages. Taking the most common label among them, with no LLM, scores 81.4%, and the
  closest example alone 77.6%. This check was added after seeing the LLM result.
- Peak GPU memory was about 4 GB.
- **Speed is a pessimistic figure**: the fast kernels this architecture is designed for were not
  installed, so transformers used its slower reference code.
- This is one small model and one prompt per style. It does not show what a larger model, a tuned
  prompt, intent descriptions or fine-tuning would do.
- Messages were processed one at a time, because padded batches shifted this model's scores.

![Accuracy by share routed](../reports/figures/accuracy_by_share.png)

## Calibration and the hand-off threshold

Numbers: `reports/calibration.json`. Temperature scaling rescales confidence with one number and
never changes the predicted intent. It was fitted on one half of validation and scored on the
other, both ways round.

| | Benchmark | Transformer |
|---|---|---|
| Calibration error, raw to scaled | 0.118 to 0.020 | 0.024 to 0.013 |
| Routed, threshold held out, raw | 90.4% | 95.9% |
| Routed, threshold held out, scaled | 91.9% | 95.9% |

- Scaling matters for the benchmark and little for the transformer. Middle confidence groups hold
  few messages and stay noisy ([figure](../reports/figures/reliability.png)).
- For the held-out rows, a threshold was picked on one random half and measured on the other,
  500 times. Accuracy of routed messages **averaged 95.0% but reached 95% only about half the
  time** (transformer: 90% of splits between 93.4% and 96.5%). If 95% is a minimum, the
  threshold should aim higher.

## Unfamiliar topics

Numbers: `reports/unfamiliar.json`. Both models were retrained without 11 intents, three times
with different groups. The threshold was set for 95% accuracy on familiar messages.

| Average of three rounds | Benchmark | Transformer |
|---|---|---|
| Familiar messages routed | 90.9% | 96.4% |
| **Unfamiliar messages routed anyway** | **47%** | **64%** |
| Accuracy of all routed messages | 87.3% | 85.4% |
| Separation of familiar and unfamiliar (AUROC) | 0.86 | 0.85 |

- **A confidence threshold is a weak guard against new topics.** Between about half and two
  thirds of them are routed anyway, always to a wrong intent, and accuracy falls well below 95%.
- The transformer lets more through mainly because its threshold is looser: both models separate
  the two groups about equally well.
- Hidden banking intents resemble the remaining ones, so this is a hard version of the problem.
  Unrelated messages might be easier to catch; that was not tested.
- Thresholds and the routed shares here were measured on the same familiar messages.

![Confidence for familiar and hidden intents](../reports/figures/unfamiliar.png)

## Test results (3,080 messages, run once)

Numbers: `reports/test.json`. Fixed beforehand: both models fitted on the training part only,
raw confidence, thresholds taken from validation, aiming at 96% (main) and 95%.

| Test | Benchmark | Transformer |
|---|---|---|
| Accuracy | 91.1% (90.1 to 92.0) | 92.9% (92.0 to 93.8) |
| Macro-F1 | 0.911 | 0.929 |
| Aim 96%: routed / accuracy of routed | 88.1% / 95.6% | 93.4% / 96.0% |
| Aim 95%: routed / accuracy of routed | 90.0% / 95.1% | 95.7% / 95.2% |
| Calibration error | 0.111 | 0.027 |

- **Transformer against benchmark:** accuracy +1.8 points (95% interval 0.8 to 2.7), messages
  routed at the main threshold +5.3 points (4.1 to 6.4).
- **The thresholds held up.** Both models met 95% with either threshold. At the main one, the
  lower ends of the intervals (94.8% and 95.3%) show the margin is small for the benchmark.
- Removing the 25 messages that also appear in training changes each score by less than 0.1
  points.
- Test results are close to validation, which is expected: both come from the same collection.
  It says nothing about later periods or new topics.
