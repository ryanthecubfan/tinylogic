# GödelQuark: a 100% candidate below the parameter ceiling

## Outcome and qualification

The **3,148-parameter teacher-supervised neural stack controller** reached the
declared finite success criterion in three independently initialized runs.
Training has stopped. No candidate exceeded 14,392 parameters in this iteration,
well below the user-authorized ceiling of 65,536.

This is **not** a claim that the original end-to-end MoE achieved perfect general
Boolean evaluation. The successful candidate uses an explicit stack and local
action supervision. We supply the generic memory mechanics and action vocabulary;
the network learns raw-character syntax actions, reductions, and answer bits.
It is supervised algorithm distillation and compositional reuse, not emergence.

## What we tried

| Experiment | Parameters | Original examples | Fresh final examples | Depth stress |
| --- | ---: | ---: | ---: | ---: |
| Broader nested-data MoE | 14,392 | 530/530 | 2,295/2,384 | Not run |
| Longer-data MoE continuation with rate decay | 14,392 | 530/530 | 2,412/2,472 | 806/926 |
| Learned stack, seed 1 | 3,148 | 530/530 | 11,744/11,744 | 926/926 |
| Learned stack, seed 2 | 3,148 | 530/530 | 11,744/11,744 | 926/926 |
| Learned stack, seed 3 | 3,148 | 530/530 | 11,744/11,744 | 926/926 |

The fresh sets differ between experiment families. These numbers are not a
matched-data architecture leaderboard. The stack also passes all earlier final
sets, which are honestly labeled reused evidence rather than fresh tests.

Before training, each candidate's structural test set was serialized. The stack
fresh set contains all 11,744 assignments of 32 shapes with 8-12 operators,
excluded from every earlier evaluation set. Stack training uses local state/action
contexts, not complete test expressions. Identical local Boolean operations
appear in training: that primitive-level supervision is intentional and explicit.

## Independent verification

For each of the three stack models:

- **15,114/15,114 local contexts** select the correct action. This is exhaustive
  training-domain coverage, not a holdout. Minimum probability margins are
  0.06956, 0.07798, and 0.26634 for seeds 1, 2, and 3.
- **13,802/13,802 expressions**, exhaustively covering zero to four operators.
- **6/6 boundary expressions** of length 4,094: NOT depth 1,364 and binary-chain
  depth 1,023, with both bit values.
- A separately implemented iterative oracle agrees with the original recursive
  oracle on exhaustive/boundary cases and every fresh test label.
- Every one of the 3,148 analytic parameter gradients was finite-difference
  checked before training. Inference is read-only; zero-weight controls cannot
  evaluate the language, and runtime inference does not call either oracle.

Some sets overlap. Do not add these counts into a claimed number of independent
test cases. General input validity is assumed; malformed syntax classification
was not a success requirement. Runtime input limit remains 4,096 characters.

The exhaustive local check supports a conditional compositional argument: every
legal next action is correct for any observable stack context, and the supplied
VM composes those actions. This is stronger than random examples alone, but it
is not a machine-checked proof of the implementation or unlimited-resource claim.

## Paired interventions, completed first

All 2,928 unordered character-pair interventions were tested across the 20
previously selected single-removal-resilient expressions. **18/20** have a
breaking pair. The other two survive every pair in this probe. No weights changed.

On `(!(1&(!(1|0)))).`, removing expert 2 at character 6 `(` alone or character
7 `!` alone preserves answer 1. Removing it at both changes P(1) to
2.911e-12 and gives the wrong answer 0. These labels are one-based.
The [animation](http://127.0.0.1:7351/pair.html) displays four real independent
forward passes. It does not manufacture intermediate backpropagation or training.

## Inspect and run the successful model

[Open the learned-stack debugger](http://127.0.0.1:7351/stack.html).

Enter an expression, choose a seed, step through learned stack actions, inspect
64 hidden activations, and click any of the 3,148 weights. The snapshot animation
uses saved initialization and every 500-update checkpoint. Each seed trained
in about a second, so there are no invented minute-1 or minute-10 snapshots.

The fixed first-seed checkpoint is the default deliverable, not whichever seed
looks best on the final test:

```sh
go run . -stack-checkpoint runs/iterations/neural-stack-20260905-215317/seed-1/selected.json -program '(!(1&(!(1|0)))).' -out new-stack-trace.json
```

The runtime network is `36 → 64 tanh → 12 softmax actions`:
2,304 input weights + 64 hidden biases + 768 output weights + 12 output biases.
Persistent stack contents are additional working memory, not trainable parameters.
Actions use deterministic argmax. Temperature tuning, larger models, and
learned sparse/dense attention were not needed and were not claimed as tested.

## Preserved artifacts

- Paired removals: `runs/trial-20260905-204733.868335000/expert-pairs.json`.
- Paired animation source: the same directory's `pair-replay.json`.
- Broader-data trial: `runs/iterations/diverse-moe-20260905-214118/`.
- Longer continuation: `runs/iterations/continued-moe-20260905-214544/`.
- Successful three-seed trial: `runs/iterations/neural-stack-20260905-215317/`.
- Final table: that directory's `results.json`.
- Independent verification and checkpoint fingerprints: `independent-verification.json`.
- Each seed retains initialization, 500-update snapshots, selected checkpoint,
  optimizer state, JSONL events, scores, and a recorded example trace.

Legacy trial files and failed results were preserved. The new experiments run
outside the old training manager; its displayed 3,960-second allowance refers
only to legacy managed trials, not this newly authorized iteration series.
The two MoE trials used approximately 180 and 240 seconds, respectively. The
three stack training runs together used approximately three seconds before
evaluation. All work ran locally on a MacBook; no remote or paid compute.

### Manifest naming correction

The first generated evaluation manifests reused an older `training_shapes`
field name to store their **reserved evaluation structures**. These structures
were excluded from the MoE training samplers, not supplied as training examples.
The frozen files and hashes are preserved unchanged. The helper now writes
`reserved_shapes` for future manifests to remove this naming ambiguity.

### Training-method reproducibility caveat

MoE continuation's learning rate was wall-time based, as preregistered. Its saved
weights/optimizer are reproducible artifacts, but a rerun's exact weight trajectory
can differ with machine timing. The successful stack training uses fixed seeds,
fixed batch counts and learning rate, deterministic sampling, and fixed 500-step
selection checks. No test results choose its training checkpoint.

## What success means here

We have a tiny inspectable model meeting 100% on all declared finite result sets,
including fresh compositions and strong depth tests, under an explicitly supplied
stack architecture. We do not have evidence that a plain end-to-end RNN/MoE has
discovered a universally correct interpreter from final answers alone.
