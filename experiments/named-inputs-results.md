# Eight named inputs and shared fan-out

## Ready to use

Open `http://127.0.0.1:7351/stack.html`. The default selected model is now the
eight-input named stack controller, with XOR preloaded:

```text
Register:    A=1 B=0 C=0 D=0 E=0 F=0 G=0 H=0
Expression:  ((A|B)&(!(A&B))).
Output:      1
```

Click register bits to rerun the model. A name always refers to the same supplied
register entry, wherever it appears in the expression. The wiring diagram draws
each input once and connects it to every consuming gate. Separate gate input
pins distinguish fan-out from accidentally joining two signals together.

Check truth table tests all assignments of used inputs (four for this XOR).
Include unused inputs checks all 256 register assignments. The table compares
actual model outputs with a separate exact checker, and rows can be replayed.
The checker cannot supply or repair the model output. The wiring diagram is
structural, not a neural activation scan; highlighted wires identify a register
read. Existing stack stepping, hidden activations and weight snapshots remain.

## Learned architecture

| Component | Dimensions | Parameters |
| --- | --- | ---: |
| Input to hidden | 66 x 64 | 4,224 |
| Hidden bias | 64 | 64 |
| Hidden to action | 64 x 14 | 896 |
| Action bias | 14 | 14 |
| Total | | 5,198 |

The 66 input features are 18 token categories (the original ten including unknown
and EOF, plus A-H), 16 one-hot register features, and 32 features for the top four
stack entries. The raw name token and the entire register go directly into the
network. Inference does not substitute names with literals or look up a variable
to prescribe a push action. The learned controller chooses that action itself.

The 14 actions and discrete stack VM are unchanged. Model code accepts register
widths 1-16; 16 would have 6,734 parameters. Width belongs to the checkpoint and
changing it requires a separately trained model, not passing extra runtime bits.
Only eight inputs have been trained and validated here. Interactive truth tables
are capped at 256 rows. The expression safety limit remains 4,096 bytes.

This supports named **input** fan-out. Named intermediate gates, shared computed
subcircuits, multiple outputs and conditional control flow are not added.

## Training boundary

This is a feature extension of the verified **action-supervised** evaluator.
It is not a final-answer-only success. The parent is the existing 3,662-parameter
rejection-capable scratch checkpoint. Its weights were copied into the expanded
layout; new input-name columns were randomized, and register columns initially
zeroed to preserve literal behavior. Adam state was reset. All old weights on
disk remain untouched. Minute zero is therefore a warm-start initialization,
not a wholly random network.

Training supplied local stack-action and named-lookup labels, with fresh random
register assignments. It did not train on whole XOR circuits or the frozen
whole-expression evaluation set. One seed was trained. Selection required zero
errors across all 446,976 reachable context/token/register combinations and a
minimum winning-action margin of 0.01. At update 10,500 it reached zero errors
with margin 0.1406535. Training plus selection checks took 14.913 seconds.

## Evidence

- **446,976/446,976** exhaustive local context/register checks.
- **25,344/25,344** frozen end-to-end checks: lookup, NOT, XOR for all 28 pairs
  of named inputs, a multiplexer, all eight inputs, 40 random held-out
  compositions, and invalid syntax, each across all 256 registers.
- **22,856/22,856** additional independent checks: exhaustive up-to-two-operator
  programs renamed across every pair of names, used-bit assignments, different
  unused-bit settings, and eight 4,094-byte boundary examples. These overlap
  some earlier cases and must not be described as 48,200 unique examples.
- Two independent value-checking paths agree on all frozen labels.
- Five prior successful checkpoint files verified unchanged.
- Finite-difference gradients checked for every new weight. Literal behavior
  before fine-tuning is exactly preserved across all 256 register assignments.
- HTTP tests verify missing registers, path isolation and four-/256-row tables.
- Browser verification: XOR 4/4 and 256/256; B changes answer; unused C does not;
  one A and one B node, each with two outgoing wires; stepping at A shows its
  raw token and all eight register values. No browser console errors observed.

All named/model, HTTP and independent verification tests passed. Full Go tests,
Go vet, targeted race checks and JavaScript syntax checks passed. These are
finite empirical checks, not a formal proof of unrestricted behavior.

## Input and error policy

The register is supplied in A-first order and must contain exactly eight binary
values. Missing bits, nonbinary values and names outside the checkpoint's range
are interface errors, not learned rejection. Other malformed syntax can trigger
the model's learned reject action. Oversized input remains a runtime safety error.
The diagram/truth-table parser may reject malformed syntax independently; it
does not override what the learned inference trace reports.

CLI example (choose a new output path):

```sh
go run . \
  -stack-checkpoint runs/iterations/neural-stack-named-20260905-235322/seed-1/selected.json \
  -program '((A|B)&(!(A&B))).' \
  -inputs 10000000 \
  -out new-xor-trace.json
```

`POST /api/stack` accepts a separate `register: [1,0,0,0,0,0,0,0]` alongside
the trial, seed, snapshot and program. `POST /api/named-table` adds optional
`all_register_bits: true`. Every request remains loopback-only/same-origin.

## Saved artifacts

`runs/iterations/neural-stack-named-20260905-235322/` contains the protocol,
frozen evaluation and local development sets, results, independent verification,
preservation hashes and a CLI XOR smoke trace. Its `seed-1/` directory contains
minute zero, every 500-update checkpoint, selected weights and optimizer, and
the append-only training event log. Training finished before minute one.

Selected checkpoint SHA-256:
`262265f1e24a7bc8e00b889e66a216624de4c340b63bb6f0fe0980d205d1cede`.

To start a separately logged training run:

```sh
GODELQUARK_NAMED=1 go test -run '^TestRunNamedExperiment$' -v -count=1 -timeout 7m
```

The browser defaults to the new named-input checkpoint. Older models remain
selectable and their artifact files are not changed. The local server was
restarted only after confirming it was idle; its existing training allowance
was preserved. No training remains running.
