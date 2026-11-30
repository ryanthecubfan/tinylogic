package main

import (
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"os"
	"strings"
)

type StackInspection struct {
	Architecture   string           `json:"architecture"`
	ParameterCount int              `json:"parameter_count"`
	Weights        []float64        `json:"weights"`
	Blocks         []ParameterBlock `json:"parameter_blocks"`
	Trace          StackTrace       `json:"trace"`
	ExecutionError string           `json:"execution_error,omitempty"`
	StackSymbols   string           `json:"stack_symbols"`
	InputOffset    int              `json:"stack_input_offset"`
	SlotWidth      int              `json:"stack_slot_width"`
	RejectCapable  bool             `json:"reject_capable"`
	Register       []int            `json:"register,omitempty"`
	RegisterWidth  int              `json:"register_width,omitempty"`
	Circuit        *NamedCircuit    `json:"circuit,omitempty"`
	CircuitError   string           `json:"circuit_error,omitempty"`
}

func ReadNeuralStack(path string) (*NeuralStack, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var c struct {
		Architecture string    `json:"architecture"`
		Weights      []float64 `json:"weights"`
	}
	if err = json.Unmarshal(raw, &c); err != nil {
		return nil, err
	}
	if c.Architecture != "neural-stack-v1" || len(c.Weights) != StackParameters {
		return nil, fmt.Errorf("invalid neural-stack checkpoint")
	}
	for _, w := range c.Weights {
		if math.IsNaN(w) || math.IsInf(w, 0) {
			return nil, fmt.Errorf("nonfinite weight")
		}
	}
	return &NeuralStack{Weights: c.Weights}, nil
}

func InspectNeuralStack(path, program string) (StackInspection, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return StackInspection{}, err
	}
	var header struct {
		Architecture string `json:"architecture"`
	}
	if err = json.Unmarshal(raw, &header); err != nil {
		return StackInspection{}, err
	}
	if header.Architecture == "neural-stack-reject-v1" {
		return inspectRejectStack(raw, program)
	}
	if header.Architecture == NamedArchitecture {
		return StackInspection{}, fmt.Errorf("named-input checkpoint requires a separate register (-inputs in the CLI)")
	}
	m, err := ReadNeuralStack(path)
	if err != nil {
		return StackInspection{}, err
	}
	tr, runErr := m.Run(program, true)
	result := StackInspection{Architecture: "teacher-supervised neural stack", ParameterCount: StackParameters, Weights: m.Weights, Trace: tr,
		StackSymbols: StackSymbols, InputOffset: 8, SlotWidth: 7,
		Blocks: []ParameterBlock{{"input_to_hidden", 0, StackHidden, StackInputs}, {"hidden_bias", StackBias, StackHidden, 1}, {"hidden_to_action", StackOutput, StackActions, StackHidden}, {"action_bias", StackOutputBias, StackActions, 1}}}
	if runErr != nil {
		result.ExecutionError = runErr.Error()
	}
	return result, nil
}

func WriteStackTrace(path, program, output string) error {
	r, err := InspectNeuralStack(path, program)
	if err != nil {
		return err
	}
	return writeStackInspection(r, program, output)
}

func writeStackInspection(r StackInspection, program, output string) error {
	b, err := json.MarshalIndent(r, "", "  ")
	if err != nil {
		return err
	}
	f, err := os.OpenFile(output, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0644)
	if err != nil {
		return err
	}
	_, err = f.Write(append(b, '\n'))
	closeErr := f.Close()
	if err != nil {
		return err
	}
	if closeErr != nil {
		return closeErr
	}
	if r.ExecutionError != "" {
		return fmt.Errorf("trace saved, but model execution failed: %s", r.ExecutionError)
	}
	if r.Trace.Rejected {
		fmt.Printf("%q -> REJECT (%d parameters)\n", program, r.ParameterCount)
	} else {
		fmt.Printf("%s -> %d (%d parameters)\n", program, r.Trace.Output, r.ParameterCount)
	}
	return nil
}

// A learned pushdown controller. Runtime contains no Boolean evaluator/parser.
// Supplied machinery: observe current character + four stack slots, execute one
// selected generic stack action. Learned: which action, including the pushed bit.
const (
	StackSymbols    = "01&|!(" // 6 symbols; category 6 means empty.
	StackInputs     = 8 + 4*7
	StackHidden     = 64
	StackActions    = 12
	StackBias       = StackInputs * StackHidden
	StackOutput     = StackBias + StackHidden
	StackOutputBias = StackOutput + StackHidden*StackActions
	StackParameters = StackOutputBias + StackActions
)

var stackActionNames = []string{"push 0", "push 1", "push &", "push |", "push !", "push (", "pop 3, push 0", "pop 3, push 1", "pop 4, push 0", "pop 4, push 1", "emit 0", "emit 1"}

type NeuralStack struct {
	Weights []float64 `json:"weights"`
}
type StackStep struct {
	Index         int       `json:"index"`
	Symbol        string    `json:"symbol"`
	Before        []int     `json:"stack_before"`
	After         []int     `json:"stack_after"`
	Inputs        []int     `json:"active_inputs"`
	Hidden        []float64 `json:"hidden"`
	Probabilities []float64 `json:"probabilities"`
	Action        int       `json:"action"`
	ActionName    string    `json:"action_name"`
}
type StackTrace struct {
	Program  string      `json:"program"`
	Output   int         `json:"output"`
	Rejected bool        `json:"rejected,omitempty"`
	Steps    []StackStep `json:"steps"`
}

func NewNeuralStack(seed int64) *NeuralStack {
	m := &NeuralStack{Weights: make([]float64, StackParameters)}
	r := rand.New(rand.NewSource(seed))
	for i := 0; i < StackBias; i++ {
		m.Weights[i] = (2*r.Float64() - 1) * math.Sqrt(6.0/(StackInputs+StackHidden))
	}
	for i := StackOutput; i < StackOutputBias; i++ {
		m.Weights[i] = (2*r.Float64() - 1) * math.Sqrt(6.0/(StackHidden+StackActions))
	}
	return m
}

func stackInput(token int, top [4]int) []int {
	x := []int{token}
	for i, s := range top {
		x = append(x, 8+i*7+s)
	}
	return x
}

func (m *NeuralStack) classify(x []int) ([]float64, []float64, int) {
	h := make([]float64, StackHidden)
	for i := range h {
		z := m.Weights[StackBias+i]
		for _, j := range x {
			z += m.Weights[i*StackInputs+j]
		}
		h[i] = math.Tanh(z)
	}
	p := make([]float64, StackActions)
	max := math.Inf(-1)
	for a := range p {
		z := m.Weights[StackOutputBias+a]
		for i, v := range h {
			z += m.Weights[StackOutput+a*StackHidden+i] * v
		}
		p[a] = z
		max = math.Max(max, z)
	}
	total := 0.0
	best := 0
	for a := range p {
		p[a] = math.Exp(p[a] - max)
		total += p[a]
		if p[a] > p[best] {
			best = a
		}
	}
	for a := range p {
		p[a] /= total
	}
	return h, p, best
}

func (m *NeuralStack) gradient(x []int, target int) ([]float64, float64) {
	h, p, _ := m.classify(x)
	g := make([]float64, StackParameters)
	dh := make([]float64, StackHidden)
	for a, prob := range p {
		d := prob
		if a == target {
			d--
		}
		g[StackOutputBias+a] = d
		for i, v := range h {
			g[StackOutput+a*StackHidden+i] = d * v
			dh[i] += d * m.Weights[StackOutput+a*StackHidden+i]
		}
	}
	for i, v := range h {
		d := dh[i] * (1 - v*v)
		g[StackBias+i] = d
		for _, j := range x {
			g[i*StackInputs+j] += d
		}
	}
	return g, -math.Log(p[target])
}

func (m *NeuralStack) Run(program string, record bool) (StackTrace, error) {
	tr := StackTrace{Program: program, Output: -1}
	if len(m.Weights) != StackParameters {
		return tr, fmt.Errorf("wrong neural-stack parameter count")
	}
	if len(program) == 0 || len(program) > 4096 {
		return tr, fmt.Errorf("program must contain 1-4096 characters")
	}
	stack := []int{}
	for at, c := range []byte(program) {
		token := strings.IndexByte(MoEAlphabet, c)
		if token < 0 {
			return tr, fmt.Errorf("unknown character at %d", at)
		}
		top := [4]int{6, 6, 6, 6}
		for i := range top {
			if len(stack) > i {
				top[i] = stack[len(stack)-1-i]
			}
		}
		x := stackInput(token, top)
		h, p, action := m.classify(x)
		step := StackStep{Index: at, Symbol: string(c), Inputs: x, Hidden: h, Probabilities: p, Action: action, ActionName: stackActionNames[action]}
		if record {
			step.Before = append([]int{}, stack...)
		}
		// Generic VM operations only. No dispatch on character, operator truth,
		// nesting, oracle result, or a syntactic parse occurs here.
		switch {
		case action < 6:
			stack = append(stack, action)
		case action < 10:
			pop := 3
			if action >= 8 {
				pop = 4
			}
			if len(stack) < pop {
				return tr, fmt.Errorf("learned action underflows stack at %d", at)
			}
			stack = append(stack[:len(stack)-pop], action%2)
		default:
			if at != len(program)-1 {
				return tr, fmt.Errorf("learned premature emit at %d", at)
			}
			tr.Output = action - 10
		}
		if record {
			step.After = append([]int{}, stack...)
			tr.Steps = append(tr.Steps, step)
		}
	}
	if tr.Output < 0 {
		return tr, fmt.Errorf("model did not emit an answer")
	}
	return tr, nil
}
