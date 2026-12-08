# Project plan

## Business question

A bank receives customer messages that must reach the right team. Which messages can be routed
automatically, and which should go to a person?

## Data

BANKING77 (PolyAI), licensed CC BY 4.0: short customer messages in 77 intents. The publisher
states 10,003 training and 3,080 test messages, confirmed after download.

Casanueva, Temcinas, Gerz, Henderson and Vulic (2020), "Efficient Intent Detection with Dual
Sentence Encoders", 2nd Workshop on NLP for Conversational AI. https://arxiv.org/abs/2003.04807

## Evaluation

- The publisher's test file is held out and used once, at the end.
- A validation set is taken from the training file, stratified by intent. All choices
  (settings, prompts, thresholds) are made on it.
- Accuracy and macro-F1 for classification.
- Calibration error, and the share of messages that can be routed automatically while keeping
  a target accuracy (95%, an assumption).
- Time per message and memory use on one laptop.
- Bootstrap intervals for differences between models.

## Models, introduced progressively

1. TF-IDF with logistic regression: the benchmark to beat.
2. A fine-tuned small transformer.
3. A small open LLM running locally, without and with example messages in the prompt.

## Hand-off to a person

- Route automatically only above a confidence threshold chosen on validation.
- Unfamiliar topics: train with some intents removed, then check whether their messages are
  handed off. The data has no true out-of-scope messages, so this only approximates them.

## Risks and limitations

- A well-known benchmark with short, clean, English messages; real inboxes are messier.
- Some intents are very similar, and published work reports labelling errors.
- No dates, so drift over time cannot be tested.
- An LLM may have seen this public dataset in training, which would flatter its score.
- Costs and the accuracy target are assumptions.

## Roadmap

| Phase | Output |
|---|---|
| 2 | Structure, configuration, environment, smoke tests |
| 3 | Download, checks, exploration |
| 4 | Benchmark and transformer |
| 5 | Local LLM, calibration, hand-off |
| 6 | Tests and clean-environment rerun |
| 7 | README, results, licence, GitHub |
