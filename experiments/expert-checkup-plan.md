# Expert checkup: no new training

Use only the fixed final MoE checkpoint from trial
`trial-20260905-204733.868335000`, step 224593. Preserve weights, optimizer,
training summary, and event log. No ordinary-RNN training is authorized by this
checkup request.

Evaluate all 530 existing examples under six conditions: normal routing,
disable expert 0, 1, 2, or 3 individually, and an equal mixture. Interventions
apply at every character. Disabling renormalizes the surviving softmax weights.

Report each condition's exact accuracy, loss, cases harmed/helped relative to
normal routing, and probability changes. Break down by existing evaluation group,
presence of each operator (overlapping buckets), and maximum parentheses depth.
Preserve all per-example results and replay links. Add normal routing averages
by character as descriptive context, not semantic-role assignments.

These are exploratory analyses of previously inspected sets. Weight ablations
can perturb interacting components and put the model off its training distribution;
specific failure patterns are clues, not proof of independent expert roles.
Equal routing tests input-dependent weighting in this fixed trained model, not
whether a model trained with equal weights could perform equally well.
