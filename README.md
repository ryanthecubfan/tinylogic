# TinyLogic

TinyLogic is a small neural network that reads a Boolean logic expression one
character at a time and gives back the answer, 0 or 1. It is the project from
episode 1 of *Ryan's Playground* on the Ry on AI YouTube channel.

The code, the training runs and the exact answer checker were all written by
ChatGPT, working as Ryan's agent, in September 2026. This repo holds the parts of that project the video talks about: the code, the
saved training runs and the write-ups ChatGPT kept as it went.

**Watch the video:** [TinyLogic on Ry on AI](https://www.youtube.com/watch?v=yG-HB7Ernj4)
(YouTube, 7 minutes).

**Watch the training happen:** the
[interactive weight map](https://ryanthecubfan.github.io/Ry-on-AI/playground/2026/11/tinylogic/weightmapdemo)
plays back every weight in the 3,662-weight model as it trains from scratch.

## What the expressions look like

```text
((A|B)&(!(A&B))).
```

- `&` is AND, `|` is OR, `!` is NOT.
- Every operation sits in its own parentheses, and the expression ends with `.`.
- Inputs are the literals `0` and `1`, or the names `A` to `H`. The names read
  from an eight-switch register you supply separately.

The example above is XOR: it is 1 when exactly one of A and B is on.

## How it got there, in numbers

Each row is a separate model. The numbers are the ones used in the video.

| Model | Weights | What happened | Write-up |
| --- | ---: | --- | --- |
| First recurrent model | 4,023 | Learned its practice expressions, but only got 43-58% of new expression shapes fully right. | [lower-rate-results](experiments/lower-rate-results.md), [single-output-results](experiments/single-output-results.md) |
| Four-expert mixture | 14,392 | Better, but still missed some fresh expressions. | [moe-v1-results](experiments/moe-v1-results.md), [iteration-results](experiments/iteration-results.md) |
| Network plus a stack | 3,148 | First 100%: 11,744/11,744 fresh expressions, in three separately trained copies. | [iteration-results](experiments/iteration-results.md) |
| Stack, now able to reject bad syntax | 3,662 | Passed all 81,763 frozen test strings, valid and invalid. This is the run the weight map shows. | [rejection-results](experiments/rejection-results.md) |
| Stack with named inputs A-H | 5,198 | Passed all 25,344 end-to-end checks with zero wrong. | [named-inputs-results](experiments/named-inputs-results.md) |
| Plain network graded on final answers only | 6,401 | 99.9% on its practice expressions with new input settings, about 58% on new expression shapes. | [final-only-continuation-results](experiments/final-only-continuation-results.md) |

### The help it needed

The models that reached 100% did not learn from final answers alone. They were
given a stack to use as working memory, and they were graded on every small step
(push this symbol, combine these two values), not only on the final answer. The
network still learns which step to take from the raw characters. The last row is
the comparison: the same task graded only on the final answer. It fits its
practice set, but on new shapes it does little better than always guessing 1
(about 51%).

### The 3,662-weight run (the weight map)

- 42 inputs, 64 hidden units, 14 possible moves: 42×64 + 64 + 64×14 + 14 = 3,662.
- Trained from scratch, seed 1, for 5,500 updates in about 3 seconds.
- It was trained on 970 one-step lessons, then tested on 81,763 complete strings
  frozen before training: 26,901 valid expressions and 54,862 broken ones.

### The 5,198-weight named-input model

- Starts from the 3,662-weight model. Adding the names A-H added 24 new inputs,
  so 24 × 64 = 1,536 new weights.
- The old weights were not frozen. The whole network kept training from its
  trained values, which took about 15 seconds.
- It trained on 2,522 one-step lessons, never on a whole expression.
- The 25,344 checks run each test expression across all 256 register settings:
  lookup, NOT, XOR for all 28 pairs of names, a multiplexer, all eight inputs,
  40 random held-out compositions and broken syntax.

These are finite tests, not a proof that the model is right on every possible
expression.

## Run it yourself

You need [Go](https://go.dev/dl/) 1.22 or newer. It uses only the standard
library, so there is nothing else to install.

```sh
git clone https://github.com/ryanthecubfan/tinylogic.git
cd tinylogic
go build -o tinylogic .
```

Run the named-input model on XOR with A on and everything else off:

```sh
./tinylogic \
  -stack-checkpoint runs/iterations/neural-stack-named-20260905-235322/seed-1/selected.json \
  -program '((A|B)&(!(A&B))).' \
  -inputs 10000000 \
  -out xor.json
```

```text
((A|B)&(!(A&B))). -> 1 (5198 parameters)
```

- `-inputs` is the register, in order A to H. `10000000` means A=1, the rest 0.
- `-out` must be a new file each time. It holds every step: the character read,
  the move picked, the model's confidence and the stack before and after.
- Keep the single quotes. The shell treats `!`, `&` and `|` as special.

Broken syntax gets rejected (Demo 5 in the video):

```sh
./tinylogic \
  -stack-checkpoint runs/iterations/neural-stack-named-20260905-235322/seed-1/selected.json \
  -program '(A&).' \
  -inputs 10000000 \
  -out reject.json
```

```text
"(A&)." -> REJECT (5198 parameters)
```

### The step-by-step debugger

```sh
./tinylogic -serve
```

Then open http://127.0.0.1:7351/stack.html. You can toggle the register bits,
step through each move on the stack, see the 64 hidden activations, compare the
model against the exact checker in a truth table and click any weight. It only
listens on your own machine.

### Tests

```sh
go test ./...
```

The experiments that produced the saved runs are Go tests that only run when you
ask for them. For example, this retrains the named-input model into a new,
separately logged run:

```sh
GODELQUARK_NAMED=1 go test -run '^TestRunNamedExperiment$' -v -count=1 -timeout 7m
```

## What's in here

- `*.go`: the model, the training code, the stack machine, the exact checker
  (`oracle.go`) and the command line.
- `web/`: the local debugger pages.
- `runs/`: saved training runs, with initial weights, snapshots, the selected
  weights, optimizer state, training logs and scores.
- `experiments/`: the plans and results ChatGPT wrote, one pair per experiment.

The project was first called GödelQuark, and the Go module still uses its
original name, `tiny-logic`. Some write-ups mention other runs from the same
project that aren't in this repo; they weren't part of the video.

## License

MIT. See [LICENSE](LICENSE).
