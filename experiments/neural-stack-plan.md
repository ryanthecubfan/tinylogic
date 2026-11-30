# Learned stack controller: explicit architecture and supervision change

The raw-character dense MoE reached 530/530 original examples twice, but the
first fresh final scored 2295/2384 and the longer continuation's fresh final
scored 2412/2472. More diverse training helps substantially without eliminating
errors. This motivates testing an explicit, reusable discrete memory structure.

## Supplied versus learned

This is NOT the same final-answer-only training setup. The supplied architecture
is a generic pushdown machine with a neural controller. Input remains one raw
character at a time, including parentheses. The controller observes that token
and four top-of-stack symbols. It predicts one of twelve actions: push one of
six symbols, pop three/four and push a predicted bit, or emit a predicted bit.
The interpreter executes the selected generic action. It contains no Boolean
gate evaluator, oracle call, expression parser, or character-based action rule.

We supply the stack, observable slots, and action vocabulary. We train the
controller's syntax handling, reduction choice, and resulting bit with teacher
action labels, including intermediate results. Thus this is supervised
algorithm distillation into a neural controller, not spontaneous discovery of
a stack, not emergence, and not an end-to-end-only victory.

The neural network is 36 inputs → 64 tanh hidden units → 12 softmax actions:
3,148 trainable scalar parameters. Stack contents are runtime memory, not
additional trainable weights; memory use grows with input length. All actions
use deterministic argmax, not sampling or a temperature search.

## Training coverage and independent composition tests

Training rows enumerate local action contexts, not complete long expressions:

- Six push characters × every 7^4 observable stack context.
- Emission for each top bit × every 7^3 lower context.
- Every unary/binary Boolean reduction context, labels from the separate oracle.

This deliberately covers all legal local decisions, even with arbitrary lower
stack context. Evaluate the full local table for learned action correctness.
All complete nested test expressions remain separate composition tests, but
local primitive truth tables are supervised training data. Do not describe the
local-table check as a holdout. Explicitly verify that runtime inference never
calls the teacher/oracle.

Before training, reserve 32 new shapes with 8-12 operators, all assignments,
disjoint from every previous evaluation. Also score every earlier final set,
the original 530 examples, the frozen depth stress suite, and an independently
implemented left-to-right stack oracle used only by tests. Three seeds: 1, 2, 3.
Adam .001, batch 64 sampled uniformly by action then context, fixed RNG seeds,
max 20000 updates or 180 seconds per seed. Select the first checkpoint with
zero local-table errors and minimum action probability margin >=0.05; test
complete expressions only after freezing it. If a final set fails, preserve it.

Save initialized, every 500-update inspection, minute, and final weights and
optimizer; log local-table error and margin; retain all external evaluation
failures. A finite table can support an inductive argument under the supplied
VM, but do not claim formal machine-checked proof from empirical accuracy alone.

Prior art: [stack-augmented recurrent networks](https://arxiv.org/abs/1503.01007).
Our discrete teacher-supervised controller is not a reproduction of that paper.
