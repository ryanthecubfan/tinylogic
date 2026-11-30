# Expert checkup results

No new training. Six paired inference conditions used the same fixed MoE
checkpoint and all 530 existing evaluation examples. This is a mixed collection
of familiar and previously inspected structural tests, not a new holdout score.

## Overall exact accuracy

| Condition | Correct | Accuracy | Harmed | Helped |
| --- | ---: | ---: | ---: | ---: |
| Normal routing | 401/530 | 75.66% | 0 | 0 |
| Disable expert 0 | 289/530 | 54.53% | 143 | 31 |
| Disable expert 1 | 258/530 | 48.68% | 189 | 46 |
| Disable expert 2 | 305/530 | 57.55% | 170 | 74 |
| Disable expert 3 | 339/530 | 63.96% | 121 | 59 |
| Equal mixture | 312/530 | 58.87% | 149 | 60 |

Harmed means a previously correct answer becomes wrong. Helped means the
reverse. Their net change reconciles exactly with each condition's total.
Every expert removal reduces overall accuracy. Equal routing also reduces
accuracy, showing that learned weighting matters in this fixed trained model.

## Different failure patterns

Expert 1 removal causes the largest overall accuracy drop, but it has little net
effect in the depth-4 bucket: 44/62 normally versus 43/62 without expert 1.
Expert 2 removal changes that same bucket to 22/62, and expert 3 removal to 29/62.
Expert 0 removal gives 42/62. This is evidence of different dependencies across
these examples, not proof of a dedicated nesting expert. Depth buckets have
different operator/structure compositions and are not controlled causal tasks.

Normal routing averages across all 7692 character occurrences:

| Expert | Mean mixture weight |
| --- | ---: |
| 0 | 16.12% |
| 1 | 30.49% |
| 2 | 36.07% |
| 3 | 17.31% |

The router is not globally collapsed onto a single expert in this probe. Averages
do not rule out local collapse or establish unique semantic functions.

## Important metric caveat

Equal routing decreases accuracy but also decreases mean cross-entropy loss
from 6.3418 to 2.4262. Thus learned routing improves hard decisions here while
the normal model makes some highly confident mistakes. The router does not win
on every metric. Both accuracy and loss are preserved in the report.

## Open the evidence

Interactive report:
http://127.0.0.1:7351/checkup.html?trial=trial-20260905-204733.868335000

The report filters by evaluation group, operator presence, and nesting depth;
shows harmed, helped, and all changed cases; and links directly to the exact
checkpoint and intervention in the debugger. Operator-presence buckets overlap.
All 530 per-example records and all six predictions are preserved in:
`runs/trial-20260905-204733.868335000/expert-checkup.json`.

The checkpoint SHA256 matches both its earlier MoE evaluation fingerprint and
the current on-disk checkpoint bytes. No weights or optimizer state changed.
The original training summary and event log were not modified by this analysis.

## Limits

Disabling means removing one expert and renormalizing surviving routing at every
character. That perturbs the evolving shared state and later routing too; it is
not an isolated semantic lesion. Equal routing tests this checkpoint, not an
equal-routing model retrained from scratch. All results are exploratory; the
similarly sized ordinary-RNN experiment has not been started.
