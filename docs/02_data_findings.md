# Data findings

Numbers: `reports/data_checks.json` and `reports/eda.json`.

## Checks on the publisher's files

- 10,003 training and 3,080 test messages in 77 intents, as stated by the publisher.
- Every test intent has 40 messages; training intents have 35 to 187.
- Ignoring case and punctuation: 31 repeated training messages, one text with two different
  labels, and 25 test messages that also appear in training.

## Decisions

- **The text with two labels is removed** (2 rows): its correct label cannot be known.
- **Validation split:** one fifth of the training file, stratified by intent, with near-identical
  messages kept on the same side. Result: 8,001 training and 2,000 validation messages, all 77
  intents in both.
- **Test file left unchanged**, so scores stay comparable with published ones. Scores without
  the 25 overlapping messages will also be reported.
- **Macro-F1 is reported next to accuracy**, because intent frequencies differ between the
  training and test files.

## Exploration of the training part

- Intent sizes range from 28 to 150 messages ([figure](../reports/figures/intent_counts.png)).
- Messages are short, around 10 words, with a long tail
  ([figure](../reports/figures/message_lengths.png)).
- Several intents share most of their wording
  ([figure](../reports/figures/similar_intents.png)), for example card payment against cash
  withdrawal exchange rates, and pending, failed and reverted top-ups. These are likely places
  for mistakes; the similarity measure shows shared words, not model errors.

## Limits

- Validation intents have as few as 7 messages, so per-intent validation scores are noisy.
- The overlap check finds only identical wording after cleaning, not paraphrases.
- Labels were not reviewed by hand.
