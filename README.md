# VCR: Joint Answer and Rationale

Zero-shot Qwen2.5-VL-3B (4-bit NF4) on the Visual Commonsense Reasoning benchmark.
No fine tuning: two QLoRA runs diverged to NaN in fp16 on a T4, which has no bfloat16 support.

## Results (validation, n=300, seeded)

| Config | Q->A | QA->R | Q->AR | oracle |

|---|---|---|---|---|

| naive tags | 64.00 | 61.33 | 43.67 | 66.00 |
| visual tags | 54.33 | 56.67 | 33.67 | 62.67 |
| boxes only, no labels (n=100) | 52.00 | 57.00 | 32.00 | 64.00 |
| naive + option permutation | 63.33 | 60.67 | 44.33 | 66.00 |
| naive at 802k pixels | 62.00 | 61.33 | 42.33 | 65.67 |

Q->AR is computed under the predicted answer. The oracle column conditions on the gold answer and is reported as a diagnostic only.

## Two findings

Visual prompting made the model worse. Drawing coloured region markers on the image cost about ten points of QA. A control run with boxes but no text labels scored 52.00, ruling out label occlusion as the cause.

The rationale candidates leak. Using only a sentence encoder, no image and no question, the correct answer is recoverable 72.5% of the time from the rationale set alone, against a 25% chance floor.

## Error analysis

47 errors in 100 validation questions, categorised by hand: 13 referent and grounding, 11 mental state and emotion, 9 perception, 8 causal or counterfactual, 6 near miss.

## Contents

- report doc.pdf - 4 page report
- test_predictions.jsonl - 6,546 test questions, 4x4 conditional format
- colab_experiments.ipynb - ablations, training attempts, leakage analysis
- kaggle_inferenceand_analysis.ipynb - test inference, error analysis

- zeroshot.csv, figures

## Demo

https://www.kaggle.com/code/latangieeeeeee/vcr-joint-ans-rationale-inference-analysi

## Method

Candidates are scored by reading logits at the first generated position, restricted to the four option letter tokens. No free text generation. Each question takes five forward passes, one for the answer and four for the rationale conditioned on each possible answer, batched together off a single rendered image.
