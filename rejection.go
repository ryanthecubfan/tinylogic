package main

import (
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"strings"
)

func inspectRejectStack(raw []byte, program string) (StackInspection, error) {
	var m RejectStack
	if err := json.Unmarshal(raw, &m); err != nil {
		return StackInspection{}, err
	}
	if len(m.Weights) != RejectParameters {
		return StackInspection{}, fmt.Errorf("invalid rejection checkpoint")
	}
	for _, w := range m.Weights {
		if math.IsNaN(w) || math.IsInf(w, 0) {
			return StackInspection{}, fmt.Errorf("nonfinite weight")
		}
	}
	tr, err := m.Run(program, true)
	result := StackInspection{Architecture: "teacher-supervised neural stack with learned rejection", ParameterCount: RejectParameters, Weights: m.Weights, Trace: tr, StackSymbols: StackSymbols + ".", InputOffset: 10, SlotWidth: 8, RejectCapable: true,
		Blocks: []ParameterBlock{{"input_to_hidden", 0, StackHidden, RejectInputs}, {"hidden_bias", RejectBias, StackHidden, 1}, {"hidden_to_action", RejectOutput, RejectActions, StackHidden}, {"action_bias", RejectOutputBias, RejectActions, 1}}}
	var metadata struct {
		Supervision string `json:"supervision"`
	}
	if err := json.Unmarshal(raw, &metadata); err == nil && metadata.Supervision == "final-answer-only" {
		result.Architecture = "final-answer-only neural stack (valid-expression pilot)"
	}
	if err != nil {
		result.ExecutionError = err.Error()
	}
	return result, nil
}

const (
	RejectInputs     = 42
	RejectActions    = 14
	RejectBias       = RejectInputs * StackHidden
	RejectOutput     = RejectBias + StackHidden
	RejectOutputBias = RejectOutput + StackHidden*RejectActions
	RejectParameters = RejectOutputBias + RejectActions
)

var rejectActionNames = append(append([]string{}, stackActionNames...), "reject", "push .")

type RejectStack struct {
	Weights []float64 `json:"weights"`
}

func NewRejectStack(seed int64, parent *NeuralStack) *RejectStack {
	m := &RejectStack{Weights: make([]float64, RejectParameters)}
	r := rand.New(rand.NewSource(seed))
	for i := 0; i < RejectBias; i++ {
		m.Weights[i] = (2*r.Float64() - 1) * math.Sqrt(6.0/(RejectInputs+StackHidden))
	}
	for i := RejectOutput; i < RejectOutputBias; i++ {
		m.Weights[i] = (2*r.Float64() - 1) * math.Sqrt(6.0/(RejectActions+StackHidden))
	}
	if parent != nil {
		for h := 0; h < StackHidden; h++ {
			for input := 0; input < StackInputs; input++ {
				mapped := input
				if input >= 8 {
					slot, symbol := (input-8)/7, (input-8)%7
					if symbol == 6 {
						symbol = 7
					}
					mapped = 10 + slot*8 + symbol
				}
				m.Weights[h*RejectInputs+mapped] = parent.Weights[h*StackInputs+input]
			}
			m.Weights[RejectBias+h] = parent.Weights[StackBias+h]
		}
		for a := 0; a < StackActions; a++ {
			copy(m.Weights[RejectOutput+a*StackHidden:RejectOutput+(a+1)*StackHidden], parent.Weights[StackOutput+a*StackHidden:StackOutput+(a+1)*StackHidden])
			m.Weights[RejectOutputBias+a] = parent.Weights[StackOutputBias+a]
		}
	}
	return m
}

func rejectInput(token int, top [4]int) []int {
	x := []int{token}
	for i, s := range top {
		x = append(x, 10+i*8+s)
	}
	return x
}

func (m *RejectStack) classify(x []int) ([]float64, []float64, int) {
	h := make([]float64, StackHidden)
	for i := range h {
		z := m.Weights[RejectBias+i]
		for _, j := range x {
			z += m.Weights[i*RejectInputs+j]
		}
		h[i] = math.Tanh(z)
	}
	p := make([]float64, RejectActions)
	max := math.Inf(-1)
	for a := range p {
		z := m.Weights[RejectOutputBias+a]
		for i, v := range h {
			z += m.Weights[RejectOutput+a*StackHidden+i] * v
		}
		p[a] = z
		max = math.Max(max, z)
	}
	total := 0.0
	for a := range p {
		p[a] = math.Exp(p[a] - max)
		total += p[a]
	}
	best := 0
	for a := range p {
		p[a] /= total
		if p[a] > p[best] {
			best = a
		}
	}
	return h, p, best
}

func (m *RejectStack) gradient(x []int, target int) ([]float64, float64) {
	h, p, _ := m.classify(x)
	g := make([]float64, RejectParameters)
	dh := make([]float64, StackHidden)
	for a, prob := range p {
		d := prob
		if a == target {
			d--
		}
		g[RejectOutputBias+a] = d
		for i, v := range h {
			g[RejectOutput+a*StackHidden+i] = d * v
			dh[i] += d * m.Weights[RejectOutput+a*StackHidden+i]
		}
	}
	for i, v := range h {
		d := dh[i] * (1 - v*v)
		g[RejectBias+i] = d
		for _, j := range x {
			g[i*RejectInputs+j] += d
		}
	}
	return g, -math.Log(p[target])
}

func (m *RejectStack) Run(program string, record bool) (StackTrace, error) {
	return m.runPolicy(program, record, nil)
}

// runPolicy keeps sampled training and deterministic inference on the same VM.
// The optional policy may choose an action, but receives no targets or teacher.
func (m *RejectStack) runPolicy(program string, record bool, choose func([]int, []float64, []float64, int) int) (StackTrace, error) {
	if len(m.Weights) != RejectParameters {
		return StackTrace{Program: program, Output: -1}, fmt.Errorf("invalid rejection-model dimensions")
	}
	return runStackMachine(program, record, 0, func(token int, top [4]int) ([]int, []float64, []float64, int) {
		x := rejectInput(token, top)
		h, p, a := m.classify(x)
		if choose != nil {
			a = choose(x, h, p, a)
		}
		return x, h, p, a
	})
}

// The shared VM never resolves a named input or calls an answer oracle. The
// controller receives the raw token category and chooses generic stack actions.
func runStackMachine(program string, record bool, width int, classify func(int, [4]int) ([]int, []float64, []float64, int)) (StackTrace, error) {
	tr := StackTrace{Program: program, Output: -1}
	if len(program) > 4096 {
		return tr, fmt.Errorf("input exceeds 4096-byte safety limit")
	}
	stack := []int{}
	for at := 0; at <= len(program); at++ {
		token, symbol := 9, "EOF"
		if at < len(program) {
			token = strings.IndexByte(MoEAlphabet, program[at])
			symbol = string(program[at])
			if token < 0 {
				token = 8
				symbol = fmt.Sprintf("UNKNOWN 0x%02x", program[at])
				if program[at] >= 'A' && int(program[at]-'A') < width {
					token = 10 + int(program[at]-'A')
					symbol = string(program[at])
				}
			}
		}
		top := [4]int{7, 7, 7, 7}
		for i := range top {
			if len(stack) > i {
				top[i] = stack[len(stack)-1-i]
			}
		}
		x, h, p, a := classify(token, top)
		if a < 0 || a >= RejectActions {
			return tr, fmt.Errorf("policy chose invalid action %d", a)
		}
		s := StackStep{Index: at, Symbol: symbol, Inputs: x, Hidden: h, Probabilities: p, Action: a, ActionName: rejectActionNames[a]}
		if record {
			s.Before = append([]int{}, stack...)
		}
		var runErr error
		done := false
		switch {
		case a < 6:
			stack = append(stack, a)
		case a < 10:
			pop := 3
			if a >= 8 {
				pop = 4
			}
			if len(stack) < pop {
				runErr = fmt.Errorf("learned action underflows stack at byte %d", at)
			} else {
				stack = append(stack[:len(stack)-pop], a%2)
			}
		case a < 12:
			if at != len(program) {
				runErr = fmt.Errorf("learned premature emit at byte %d", at)
			} else {
				tr.Output = a - 10
				done = true
			}
		case a == 12:
			tr.Rejected = true
			done = true
		case a == 13:
			stack = append(stack, 6)
		}
		if record {
			s.After = append([]int{}, stack...)
			tr.Steps = append(tr.Steps, s)
		}
		if runErr != nil {
			return tr, runErr
		}
		if done {
			return tr, nil
		}
	}
	return tr, fmt.Errorf("model did not emit or reject at EOF")
}
