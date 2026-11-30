package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
)

type Trace struct {
	Schema             string           `json:"schema"`
	Seed               int64            `json:"seed"`
	Program            string           `json:"program"`
	Alphabet           string           `json:"alphabet"`
	ParameterCount     int              `json:"parameter_count"`
	Blocks             []ParameterBlock `json:"parameter_blocks"`
	Targets            []int            `json:"targets"`
	Mask               []bool           `json:"output_mask"`
	LearningRate       float64          `json:"learning_rate"`
	WeightsBefore      []float64        `json:"weights_before"`
	Forward            ForwardPass      `json:"forward"`
	LossBefore         float64          `json:"loss_before"`
	Backward           BackwardPass     `json:"backward"`
	Delta              []float64        `json:"weight_delta"`
	WeightsAfter       []float64        `json:"weights_after"`
	ProbabilitiesAfter []float64        `json:"probabilities_after"`
	LossAfter          float64          `json:"loss_after"`
	Source             string           `json:"source"`
	Step               int              `json:"training_step"`
	Optimizer          string           `json:"optimizer"`
	GradientNorm       float64          `json:"gradient_norm"`
	ClipScale          float64          `json:"clip_scale"`
	OptimizerBefore    *Optimizer       `json:"optimizer_before,omitempty"`
	OptimizerAfter     *Optimizer       `json:"optimizer_after,omitempty"`
}

func TrainingStep(program string, seed int64, rate float64) (Trace, error) {
	tr := Trace{}
	if rate <= 0 || math.IsNaN(rate) || math.IsInf(rate, 0) {
		return tr, fmt.Errorf("learning rate must be positive and finite")
	}
	target, err := Evaluate(program)
	if err != nil {
		return tr, err
	}
	m := NewModel(seed)
	p, err := m.Forward(program)
	if err != nil {
		return tr, err
	}
	tr = Trace{Schema: "tiny-logic.trace.v1", Seed: seed, Program: program, Alphabet: Alphabet, ParameterCount: Parameters, Blocks: Blocks(), Targets: make([]int, Outputs), Mask: make([]bool, Outputs), LearningRate: rate, WeightsBefore: copyValues(m.Weights), Forward: p, LossBefore: Loss(p, target), Backward: m.Backward(p, target), Delta: make([]float64, Parameters)}
	copy(tr.Targets, target)
	for k := range target {
		tr.Mask[k] = true
	}
	for i, g := range tr.Backward.Gradient {
		tr.Delta[i] = -rate * g
		m.Weights[i] += tr.Delta[i]
	}
	tr.WeightsAfter = copyValues(m.Weights)
	after, _ := m.Forward(program)
	tr.ProbabilitiesAfter = after.Probabilities
	tr.LossAfter = Loss(after, target)
	return tr, nil
}

func run() error {
	program := flag.String("program", "(1&1)>(1&0)>.", "one valid Boolean program")
	seed := flag.Int64("seed", 1, "random initialization seed")
	rate := flag.Float64("rate", 0.01, "one SGD step's learning rate")
	output := flag.String("out", "trace.json", "new trace path (existing files are preserved)")
	serve := flag.Bool("serve", false, "open local learning debugger server")
	addr := flag.String("addr", "127.0.0.1:7351", "loopback server address")
	dataDir := flag.String("data", "runs", "training logs and checkpoint directory")
	budget := flag.Float64("budget-seconds", 3600, "combined active training allowance; increase only with user approval")
	auditDir := flag.String("audit-trial", "", "read-only development audit of a trial directory; writes a new -out report")
	scoreSingle := flag.String("score-single-checkpoint", "", "evaluate a fixed checkpoint on the trial-3 split; writes a new -out report")
	scoreMoE := flag.String("score-moe-checkpoint", "", "evaluate a fixed checkpoint on the frozen MoE split; writes a new -out report")
	checkup := flag.String("expert-checkup", "", "read-only router/expert checkup of a fixed MoE checkpoint; writes a new -out report")
	localize := flag.String("expert-localization", "", "read-only expert-2 single-character probe of all depth-4 examples; writes a new -out report")
	stackPath := flag.String("stack-checkpoint", "", "run a frozen learned stack controller on -program; writes a new -out trace")
	inputs := flag.String("inputs", "", "separate named-input register, A-first, e.g. 10000000 for A=1 and B-H=0")
	flag.Parse()
	if *inputs != "" && *stackPath == "" {
		return fmt.Errorf("-inputs requires a named -stack-checkpoint")
	}
	if *stackPath != "" {
		if *serve || *auditDir != "" || *scoreSingle != "" || *scoreMoE != "" || *checkup != "" || *localize != "" {
			return fmt.Errorf("choose a single operation")
		}
		if *inputs != "" {
			return WriteNamedStackTrace(*stackPath, *program, *inputs, *output)
		}
		return WriteStackTrace(*stackPath, *program, *output)
	}
	if *localize != "" {
		if *serve || *auditDir != "" || *scoreSingle != "" || *scoreMoE != "" || *checkup != "" {
			return fmt.Errorf("choose a single operation")
		}
		return WriteLocalization(*localize, *output)
	}
	if *checkup != "" {
		if *serve || *auditDir != "" || *scoreSingle != "" || *scoreMoE != "" {
			return fmt.Errorf("choose a single operation")
		}
		return WriteCheckup(*checkup, *output)
	}
	if *scoreMoE != "" {
		if *serve || *auditDir != "" || *scoreSingle != "" {
			return fmt.Errorf("choose a single operation")
		}
		return WriteScoreSet(*scoreMoE, *output, MoEEvaluation())
	}
	if *scoreSingle != "" {
		if *serve || *auditDir != "" {
			return fmt.Errorf("choose a single operation")
		}
		return WriteSingleScore(*scoreSingle, *output)
	}
	if *auditDir != "" {
		if *serve {
			return fmt.Errorf("choose either -serve or -audit-trial")
		}
		return WriteAudit(*auditDir, *output)
	}
	if *serve {
		return ServeBudget(*addr, *dataDir, *budget)
	}
	tr, err := TrainingStep(*program, *seed, *rate)
	if err != nil {
		return err
	}
	data, err := json.MarshalIndent(tr, "", "  ")
	if err != nil {
		return err
	}
	f, err := os.OpenFile(*output, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0644)
	if err != nil {
		return err
	}
	_, err = f.Write(append(data, '\n'))
	closeErr := f.Close()
	if err != nil {
		return err
	}
	if closeErr != nil {
		return closeErr
	}
	fmt.Printf("Parameters: %d\nProgram: %s\nTarget bits: ", Parameters, tr.Program)
	for i, used := range tr.Mask {
		if used {
			fmt.Printf("%d ", tr.Targets[i])
		}
	}
	fmt.Printf("\nLoss: %.9f -> %.9f\nTrace: %s\n", tr.LossBefore, tr.LossAfter, *output)
	return nil
}

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
