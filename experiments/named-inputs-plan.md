# Named inputs and fan-out: required before the explainer video

User requirement: the model must represent named inputs that can feed multiple
gates, not only expressions whose leaves are literal bits. This is a new
capability milestone, not something established by the literal-only experiments.

Status: implemented and trained for A-H. See `named-inputs-results.md` for the
checkpoint, evidence, interface and distinction from final-answer-only research.

## V1 interface

Keep one Boolean output and the existing fully parenthesized expression language.
Add an eight-bit A-H register, carried separately from the expression. Define one
expression, then evaluate it under different bindings. XOR needs only A and B;
the remaining inputs can also be varied to verify they do not affect its result.

Example circuit: `((A|B)&(!(A&B))).`

| A | B | Expected output |
| --- | --- | --- |
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

Both appearances of A refer to the same supplied signal, as do both appearances
of B. This is input fan-out, not conditional control flow. Named intermediate
nodes and shared computed subcircuits would be a further DAG-language extension;
do not imply that input names alone implement that extension.

## Learning boundary

The controller must receive the raw A/B token and the binding values. Do not
silently replace every variable with a literal in a preprocessing step and then
describe variable resolution as learned. The evaluator's stack and action set
remain explicit architectural machinery.

The implemented controller adds eight input-token categories and sixteen binding
features (one-hot zero/one for each variable), increasing 42 inputs to 66.
With 64 hidden units and the same 14 actions that is 5,198 trainable parameters.
Width is a checkpoint-level configuration: the code supports 1-16 inputs, but
only the eight-input version has been trained and validated. In particular,
names need not be pushed onto the stack: the controller may learn to push the
appropriate bit when reading a variable. Any such behavior must be tested.

## Acceptance evidence

- A single stored XOR expression gives all four correct truth-table outputs.
- Reusing a name reads the same binding at every occurrence, including nested
  occurrences and separate branches of the expression tree.
- Changes to A affect every A reference; swaps of A/B with their bindings
  preserve the corresponding behavior. Irrelevant bindings do not change output.
- Test held-out whole circuit shapes and every A/B assignment. Keep binding
  lookup, Boolean composition, and depth generalization claims distinct.
- Missing or invalid bindings have an explicit interface policy. The source of
  rejection (interface validation versus learned action) must be visible.
- The visualizer should draw a named input once with multiple outgoing wires,
  rather than presenting repeated literal leaves as independent input signals.

## Experiment coordination

Keep the successful literal evaluator and all final-answer-only trials intact.
Let already-running bounded literal-only trials finish and archive their results;
do not launch another literal-only sweep before incorporating this requirement.
Final-answer-only research and the video-ready evaluator remain separately
reported: action-supervised success must not be advertised as final-only success.
The capability extends the verified action-supervised evaluator, not a successful
final-answer-only model. The latter research remains unresolved.
