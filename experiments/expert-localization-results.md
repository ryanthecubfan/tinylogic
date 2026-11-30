# Expert 2: where does its contribution matter?

## Main finding

Removing expert 2 only at the final period changed **0 of 62 answers**.
Removing it throughout broke 34 previously correct expressions, but **20 of
those 34 survived every independent single-character removal**. Thus, for
those 20 cases, all-character removal cannot be explained by one individually
necessary character. Repeated perturbation, interactions, or recovery after a
single perturbation remain possible explanations.

This does not establish a unique semantic role, a nesting algorithm, or emergence.

## Scope and results

Same saved checkpoint, no training: 1,040 independent character probes across
every one of the 62 existing depth-4 examples. Each probe resets memory to zero,
disables expert 2 at exactly one character, and uses natural routing afterward.
Subsequent natural routing may differ because the memory was perturbed.

| Previously correct cases | Cases | Any single-character removal breaks answer | A closing-parenthesis removal breaks answer | Final-period removal breaks answer |
| --- | ---: | ---: | ---: | ---: |
| Broken by all-character removal | 34 | 14 | 2 | 0 |
| Survive all-character removal | 10 | 2 | 0 | 0 |

The categories in the last three columns overlap. The two closing-parenthesis
cases also fail at other characters. Among the 34 all-character-harmed cases,
single-character errors occur at `0`, `(`, `!`, and `)`, not at `1`, `&`, `|`,
or `.`. This pattern describes these examples, not abstract symbol functions.

The remaining 18 cases were wrong normally. A single-character removal fixes
12 of them at one or more positions. None changes answer at the period.
Expert removal is not uniformly harmful. Even two cases that survive removal
throughout can fail when removal happens at only one step.

## Character-level opportunities in the 34 harmed cases

These are individual probes, not independent expressions or structural families.

| Character | Probes breaking the answer / opportunities |
| --- | ---: |
| `0` | 14/69 |
| `1` | 0/86 |
| `!` | 3/15 |
| `&` | 0/34 |
| `(` | 11/136 |
| `)` | 2/136 |
| `.` | 0/34 |
| `\|` | 0/87 |

No final-period decision changes does **not** mean no effect on confidence or
memory. For example, on `(!(1&(!(1|0)))).`, expert 2 has 98.5% of the original
final-period routing. Removing it there changes P(1) from approximately 1 to
0.99999286, but the answer remains correct. Removing it throughout changes P(1)
to 2.087e-12 and the answer to 0. All 16 single-character removals preserve the
correct answer 1. High routing weight is not sufficient evidence of necessity
for the final binary decision.

## A matched contrast to replay

Both expressions have identical syntax and correct answer 1. They differ by
one input bit. Disable expert 2 only at the first `(`, zero-based position 0:

| Expression | Normal answer | Answer with the single removal |
| --- | ---: | ---: |
| `(0|(0|((1&1)|1))).` | 1 | 0 |
| `(0|(1|((1&1)|1))).` | 1 | 1 |

- [Replay the failing expression](http://127.0.0.1:7351/?at=0&checkpoint=step-000224593-1788641443161613000.json&expert=2&intervention=disable&program=%280%7C%280%7C%28%281%261%29%7C1%29%29%29.&trial=trial-20260905-204733.868335000)
- [Replay its matched control](http://127.0.0.1:7351/?at=0&checkpoint=step-000224593-1788641443161613000.json&expert=2&intervention=disable&program=%280%7C%281%7C%28%281%261%29%7C1%29%29%29.&trial=trial-20260905-204733.868335000)

This illustrative pair was selected after the probe. All matching candidates
and results are preserved, rather than treating this contrast as a new test.

## Important control limitation

All 34 all-character-harmed cases have target 1. Nine of the 10 unaffected
correct cases have target 0. Consequently the cohort comparison is strongly
confounded by answer value and syntax composition.

The predefined exact-shape, same-target matching rule finds matches for 28 of
the 34 harmed cases, but **all 28 reuse the same single control expression**.
Six have no eligible match. This is not 28 independent matched controls.
The harmed cohort covers five structural families. Do not interpret these
correlated examples as broad evidence for a dedicated expert role.

## Reproducibility and preservation

- Plan: `experiments/expert-localization-plan.md`, written before execution.
- Raw results: `runs/trial-20260905-204733.868335000/expert-localization.json`.
- Checkpoint: `step-000224593-1788641443161613000.json`, training step 224593.
- Checkpoint SHA256: `bc7c58cc4412b438e03ad52574fc777ac7a45cafdbe4cb45cc63c0aee953d00f`.
- Evaluation SHA256: `356ab91adc3a7b052bae2aa5da0189bfb626f7d4bf1ecb36b08e80bfacbebf4c`.

Normal and all-character predictions exactly reproduce the prior expert
checkup. Checkpoint, training summary, event log, and previous checkup hashes
were identical before and after this analysis. Existing reports are never
overwritten by the new CLI command.

Every probe preserves its final probability, loss, binary decision, original
expert routing share, immediate/final Euclidean memory displacement, and exact
checkpoint/character debugger link. The probe does not claim that unchanged
binary answers imply unchanged internal computation.
