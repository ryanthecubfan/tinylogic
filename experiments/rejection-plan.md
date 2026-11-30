# Learned rejection: fine-tune versus scratch

Preserve the three neural-stack-v1 selected checkpoints and their checksums.
No modification to the old 3,148-parameter architecture or learned weights.
All training runs are local MacBook only.

## Architecture: 3,662 parameters

Keep 64 tanh hidden units and four visible stack slots. Add UNKNOWN and EOF
input categories, a period marker stack category, a reject action, and a generic
push-period action. There are 42 inputs and 14 softmax actions:
42*64 + 64 + 64*14 + 14 = 3662. The earlier +65 estimate assumed unchanged
inputs and only one extra action; full unknown/EOF support requires this expansion.

Every raw byte is encoded as one of the original eight characters or UNKNOWN;
one EOF token is appended. Empty input therefore reaches the model as EOF.
The learned controller decides when to reject. Accepted outputs are emitted
after the period marker and EOF, preventing trailing text from being accepted.
The runtime retains a 4096-byte safety limit, stack-underflow protection, and
early-emission protection; these are runtime errors, not learned rejections.

## Teacher coverage

Use grammar-aware local action supervision, replacing the old unrestricted
push labels. Enumerate all top-four contexts reachable from valid prefixes.
The stack before termination is a sequence of unfinished frames from
`(`, `(!`, `(0&`, `(1&`, `(0|`, `(1|`, optionally followed by a completed bit.
At most four such frames suffice to enumerate all top-four suffixes; include
empty padding and each completed-bit/period state. For each context label all
10 possible input categories, including rejection of invalid next symbols.
The training oracle is never called by runtime inference.

Train matched comparisons: copy old seed-1 weights into corresponding expanded
slots for fine-tuning; initialize all weights from scratch for the comparison.
New slots use seed-1 random initialization in both. Reset Adam in both cases;
no optimizer moments are copied across changed dimensions/labels.
Fixed .001 learning rate, batch 64, balanced action-class sampling, fixed RNG.
Select the first 500-update inspection with zero local errors and minimum
probability margin >= .05. Bound each run at 20000 updates or 180 seconds.
Save initialization, every 500-update inspection, any minute boundaries, selected
weights and optimizer state, and JSONL training events.

## Frozen external evaluation

Before either training run, serialize and hash the complete test manifest:

- Original 530 valid examples and the prior 11,744 fresh composition examples.
- Existing 926 depth-stress examples and all 13,802 expressions up to four ops.
- Six valid 4094-byte boundary expressions from prior independent verification.
- All strings of lengths 0-5 over the eight language characters, partitioned by
  the separate grammar oracle into valid/invalid, not assumed invalid by mutation.
- Deduplicated single-character deletion, substitution, insertion, truncation,
  and trailing-garbage mutations of seeded valid expressions, classified by
  the grammar oracle, including spaces, ASCII unknowns, Unicode, and control bytes.
- Targeted deep missing/extra-parenthesis and end-marker failures.

Local action contexts are training data; full-string evaluation is separate
composition testing. Do not use test results to select checkpoints. Runtime
errors do not count as learned rejection. A success requires every valid input
accepted with the right bit, and every invalid input taking the reject action.
Retain all failures. Compare fine-tuning and scratch without claiming universal
correctness from finite tests. Verify original checkpoint hashes after work.
