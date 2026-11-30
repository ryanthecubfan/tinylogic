# Longer-expression continuation, same dense MoE

The broader-data candidate selected at step 185000 reached 530/530 existing
examples and 536/536 development, but 2295/2384 fresh final. That final set is
now explicitly development evidence, never called fresh again.

Continue the saved best-development weights and Adam moments, retaining all
parent evidence. Same 14,392 parameters. Parent training contained at most six
operators. Before continuation, freeze 24 new final shapes with 7-9 operators
and all assignments, excluding all previous sets. These larger structures
cannot have appeared in the parent's training. Exclude them from continuation.

Development: the union of the parent's 536 development and 2384 inspected final
examples. Exclude these structures, and previous structural tests, from training.
Training: balanced random valid expressions, zero to ten operators; linear
learning-rate decay from 0.0001 to 0.00001 over 240 seconds. Continue for at most
240 seconds or 250000 additional updates. Select the checkpoint by development
accuracy, then loss. Save minute 0, each minute, final, best, events, and hashes.
The final test is inspected only after selecting and freezing the checkpoint.
