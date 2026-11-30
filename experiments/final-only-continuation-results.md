# Final-answer-only continuation: a clear generalization gap

Current experimental model: **6,401 trainable parameters**, 64 continuous tanh
memory units, raw characters plus the eight-bit register, one final sigmoid bit.
No parser, action teacher, external stack or copied supervised weights. The
earlier discrete-stack model has 5,198 parameters and remains preserved.

This batch completed six stack-continuation trials and six recurrent-model
training runs. The result is not a reliable general Boolean evaluator. It
demonstrates that final-answer-only training can fit the tasks, and isolates a
large gap between familiar-expression accuracy and structural generalization.

## Findings

1. NOT was learned without intermediate labels. The extended full-final-loss
   stack trial solved all 2,048 lookup and 2,048 NOT cases across the full input
   register domain. OR reached 100% on its original cyclic-pair tests.
2. The remaining stack errors were not fixable by changing only the final
   classifier. In the polished checkpoint, opposing targets shared identical
   terminal observations. With its learned greedy prefix actions fixed, even
   an arbitrary final classifier is bounded at 6,092/6,144 training cases,
   exactly its observed best accuracy. This is a bound on those learned states,
   not on the architecture's capacity. Single-action counterfactual credit did
   not repair the issue.
3. A separate raw recurrent model, trained from scratch using only final-bit
   cross-entropy through its entire memory history, solved all original
   primitive training and validation cases in both random initializations.
4. Broader testing prevents an inflated success claim: the primitive RNNs did
   not solve every previously untrained ordered pair of named inputs.
5. After nested training and late learning-rate reductions, both RNNs fit all
   22,016 training cases but achieved only 57.6-59.1% on newly reserved expression
   structures. Better training fit did not produce the desired composition.

## Final nested-model results

| Test | Seed 1 | Seed 2 |
| --- | ---: | ---: |
| Training | 22,016/22,016 | 22,016/22,016 |
| Same expressions, withheld full registers | 21,999/22,016 | 21,979/22,016 |
| Fresh 3/4-operation structures | 2,415/4,096 | 2,579/4,096 |
| Fresh 5/6/7-operation structures | 2,303/4,096 | 2,261/4,096 |
| All fresh structures | 4,718/8,192 | 4,840/8,192 |
| Full primitive domain, all ordered input pairs | 34,905/36,864 | 33,328/36,864 |

The full primitive domain includes training cases and repeated names, so its
denominator must not be added to other sets as if all examples were distinct.
Both final models still pass every lookup and NOT case in that domain; AND/OR
on untrained named pairs remain imperfect.

Withheld full registers are not withheld expression structures. The training
split can already expose all assignments of the bits actually used by a given
expression, while other register bits vary. High accuracy there does not establish
an independently discovered recursive evaluation procedure.

Always predicting one scores 4,200/8,192 on the fresh structural set. The best
constant for its deep half scores 2,296/4,096. Thus deep generalization is roughly
at that simple baseline, not a robust algorithm. No runtime errors occurred in
the raw-RNN probes, but wrong emitted bits still count as failures.

The fresh structural scores were not inspected until both annealed follow-up
seeds finished. That follow-up was selected using training curves only. Its
first 15,000 updates exactly reproduce the unannealed models' weights and Adam
state, independently verified. Checkpoint selection used only training accuracy
and final-answer loss, never test accuracy.

## Stack search comparisons

All rows below retain 5,198 parameters and final-answer-only lineage. Counts
refer to the original 6,144-case primitive validation manifest.

| Method | Validation correct | Outcome |
| --- | ---: | --- |
| Isolated NOT, binary terminal reward | 5,621 | NOT incomplete |
| Clipped terminal likelihood | 4,523 | NOT incomplete |
| Unclipped direct final cross-entropy | 4,447 | NOT improving at update limit |
| Same full loss, longer run then gates | 6,083 | Lookup/NOT/OR solved on original tests; AND incomplete |
| Lower rate and less exploration | 6,085 | State-aliasing bound exposed |
| Enumerated single-action alternatives | 6,083 | No improvement |

The early NOT-only rows include untrained or forgotten AND/OR behavior. They
are not a ranking of equally trained gate models. The clipped likelihood loss
disabled direct output gradients on confidently wrong answers; the full variant
retained those gradients while still clipping the intermediate reward. This
provided no new task labels, only a different loss shape. Gradient and label-
isolation tests cover both variants and the counterfactual objective.

## Parameter accounting

| Block | Parameters |
| --- | ---: |
| Raw tokens/register to memory, 34 x 64 | 2,176 |
| Recurrent memory, 64 x 64 | 4,096 |
| Memory biases | 64 |
| Memory to final bit | 64 |
| Output bias | 1 |
| **Total** | **6,401** |

The eight register values and temporary activation histories are not trainable
parameters. Stored Go weights are float64. Neither this model nor these trials
uses a mixture of experts. The user-specified ceiling remains 65,536 parameters.

## Evidence

All directories below are under `runs/iterations/`:

- `named-not-sparse-20260906-042920.891321000`
- `named-not-terminal-20260906-042922.296623000`
- `named-not-terminal-full-20260906-043206.441584000`
- `named-not-terminal-full-longer-20260906-043438.491454000`
- `named-not-terminal-polish-20260906-043743.864823000`
- `named-not-counterfactual-20260906-044029.880251000`
- `named-raw-rnn-20260906-044621.807713000`
- `named-raw-rnn-compose-20260906-045047.909657000`
- `named-raw-rnn-compose-anneal-20260906-045329.095749000`

Each RNN directory contains seed-1 and seed-2 runs. The final directory contains
the current nested-model `selected.json` weights, saved per-stage weights,
`results.json`, `verification.json`, `full-primitive-audit.json`, and
`replay-verified.json`. Initial weights, actual minute snapshots, optimizer state,
source/dataset hashes and progress logs are retained. Warm-start snapshots are
labeled by parent lineage, not described as fresh random initialization.

Independent audits reproduced the final scores, checked 52,224 labels in the
composition protocol and all 36,864 primitive-domain labels, and confirmed all
33 prior selected checkpoints fingerprinted by the last run were unchanged.
The original working supervised debugger model was not replaced. All training
in this batch finished locally on the MacBook; none remains active.

Final validation: `go test ./...` passed in 13.702 seconds; `go vet ./...` and
`git diff --check` passed. The recurrent gradient check covers all 6,401 weights
through a nested expression. A passing test runner verifies implementation and
evidence consistency, not success of the learned generalization objective.

## Direction supported by these results

The next useful question is how to encourage reusable evaluation behavior
instead of fitting a fixed menu of expressions. A candidate experiment is
training on continuously generated structures and variable bindings, reserving
whole structural families. That experiment is not implemented or run here.
Increasing parameter count alone would not test that hypothesis. The broader
goal of 100% reliable compositional behavior remains unachieved.
