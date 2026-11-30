# Learned rejection: both approaches succeeded

## Frozen test results

The fine-tuned copy and the from-scratch candidate each passed every one of
81,763 unique strings in the manifest frozen before either training run.

| Candidate | Valid answers | Invalid inputs taking learned REJECT | Runtime errors | Selected update |
| --- | ---: | ---: | ---: | ---: |
| Fine-tuned original seed 1 | 26,901/26,901 | 54,862/54,862 | 0 | 4,500 |
| From-scratch seed 1 | 26,901/26,901 | 54,862/54,862 | 0 | 5,500 |

The new model has **3,662 trainable parameters**. Fine-tuning is the default
extension because it preserved the original behavior and reached the predefined
selection threshold sooner in this one comparison. This is not a statistical
claim that fine-tuning always converges faster. Both checkpoints remain available.

The original three 3,148-parameter checkpoints were hash-verified unchanged.
No training was performed on the original files. All work ran locally on the
MacBook. Each new training run took about two seconds; training is now stopped.

## What changed

The controller has an explicit REJECT action. UNKNOWN and EOF are input
categories; all bytes outside the eight-character alphabet map to UNKNOWN.
The runtime appends EOF even for empty input. A period is now retained as a
stack marker, and acceptance happens only after the model receives EOF.

This required 42 input features, the existing 64 hidden units, and 14 actions:
42*64 + 64 + 64*14 + 14 = 3662. The earlier estimate of +65 weights covered a
single new action with unchanged inputs, not complete unknown/EOF support.

Fine-tuning copied every existing input/hidden/output weight and bias into its
corresponding expanded location. New slots were initialized randomly. Adam was
reset for both candidates because the dimensions and labels changed. Both used
the same seeded action-balanced minibatches and .001 learning rate.

Grammar-aware supervision replaces the previous unrestricted push behavior.
There are 97 reachable top-four stack contexts and 10 next-input categories,
giving 970 supervised local lessons. The first 500-update inspection with zero
local errors and minimum probability margin >= .05 selected each checkpoint.
No complete-string test result selected weights. Selected minimum margins were
0.16009 for fine-tuning and 0.51744 for scratch.

## Examples checked through the delivered API

| Input | Result |
| --- | --- |
| `(1&0).` | 0 |
| `01.` | REJECT at the second bit |
| `(1.` | REJECT |
| `1` | REJECT at EOF |
| empty string | REJECT at EOF |
| `x.` | REJECT |
| `1..` | REJECT |

The result is a learned action, not a grammar validator silently substituted at
inference. Runtime execution still only encodes input categories, reads stack
slots, and executes the selected generic action. The Boolean oracle and grammar
teacher are used for training/testing only.

## Independent checks

- A separate predictive grammar recognizer agrees with all 81,763 validity labels.
- The independent iterative Boolean evaluator agrees on valid targets.
- Both new models also pass all earlier saved evaluation sets in the supplemental
  verification report, including intermediate MoE-era structural sets.
- All 3,662 analytic parameter gradients were finite-difference checked.
- Weight-transfer tests verify old input weights and hidden biases are copied;
  original checkpoint hashes verify preservation independently.
- Rejected smoke traces end with action 12, REJECT; runtime failures are not
  counted as rejection. Empty and unknown-input checks take this learned action.
- Oversized inputs remain bounded by the 4,096-byte runtime safety limit.

The invalid suite includes exhaustive strings of lengths 0-5, malformed
mutations of nested expressions, truncations, extra periods/expressions,
unknown ASCII/Unicode/control input, and deep missing-parenthesis cases.
Mutations were classified by the oracle rather than assumed invalid. All cases
were deduplicated. This is finite tested coverage, not a formal universal proof.

## Run and inspect

[Open the debugger](http://127.0.0.1:7351/stack.html). It defaults to the fine-tuned
extension. The trial selector retains the old valid-only model and scratch model.
The display distinguishes learned 0/1 answers, learned REJECT, and runtime errors.
Step through the final rejection or EOF action and inspect all 3,662 weights.

```sh
go run . -stack-checkpoint runs/iterations/neural-stack-reject-finetune-20260905-223433/seed-1/selected.json -program '01.' -out new-rejection-trace.json
```

This prints `REJECT` and saves a trace. The API returns `trace.rejected: true`;
`trace.output: -1` means no Boolean answer, not a third Boolean value. Learned
rejection is a successful classification, so the CLI exits successfully after
saving it. Operational/runtime errors still produce an error exit.

## Preserved evidence

- Protocol and frozen test manifest: `runs/iterations/rejection-protocol-20260905-223433/`.
- Independent audit and all checkpoint fingerprints: that directory's `verification.json`.
- Fine-tuned trial: `runs/iterations/neural-stack-reject-finetune-20260905-223433/`.
- Scratch trial: `runs/iterations/neural-stack-reject-scratch-20260905-223433/`.
- Each candidate preserves initialization, every 500-update checkpoint, selected
  weights/optimizer, JSONL logs, configuration, and complete score/failure records.
- Original model: `runs/iterations/neural-stack-20260905-215317/`, unchanged.
