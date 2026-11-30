package main

import (
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"os"
)

const NamedArchitecture = "neural-stack-named-v1"
const DefaultRegisterWidth = 8
const MaxRegisterWidth = 16

type NamedStack struct {
	Architecture string    `json:"architecture"`
	Width        int       `json:"register_width"`
	Weights      []float64 `json:"weights"`
}

func (m *NamedStack) inputs() int      { return 42 + 3*m.Width }
func (m *NamedStack) bias() int        { return m.inputs() * StackHidden }
func (m *NamedStack) output() int      { return m.bias() + StackHidden }
func (m *NamedStack) outputBias() int  { return m.output() + StackHidden*RejectActions }
func (m *NamedStack) parameters() int  { return m.outputBias() + RejectActions }
func (m *NamedStack) stackOffset() int { return 10 + 3*m.Width }

func (m *NamedStack) validate() error {
	if m.Architecture != NamedArchitecture || m.Width < 1 || m.Width > MaxRegisterWidth || len(m.Weights) != m.parameters() {
		return fmt.Errorf("invalid named-input checkpoint")
	}
	for _, w := range m.Weights {
		if math.IsNaN(w) || math.IsInf(w, 0) {
			return fmt.Errorf("nonfinite named-input weight")
		}
	}
	return nil
}

func NewNamedStack(width int, seed int64, parent *RejectStack) (*NamedStack, error) {
	if width < 1 || width > MaxRegisterWidth {
		return nil, fmt.Errorf("register width must be 1-%d", MaxRegisterWidth)
	}
	m := &NamedStack{Architecture: NamedArchitecture, Width: width}
	m.Weights = make([]float64, m.parameters())
	r := rand.New(rand.NewSource(seed))
	for i := 0; i < m.bias(); i++ {
		m.Weights[i] = (2*r.Float64() - 1) * math.Sqrt(6.0/float64(m.inputs()+StackHidden))
	}
	for i := m.output(); i < m.outputBias(); i++ {
		m.Weights[i] = (2*r.Float64() - 1) * math.Sqrt(6.0/float64(StackHidden+RejectActions))
	}
	if parent != nil {
		if len(parent.Weights) != RejectParameters {
			return nil, fmt.Errorf("invalid parent dimensions")
		}
		for h := 0; h < StackHidden; h++ {
			for j := 0; j < RejectInputs; j++ {
				dest := j
				if j >= 10 {
					dest = j + 3*width
				}
				m.Weights[h*m.inputs()+dest] = parent.Weights[h*RejectInputs+j]
			}
			// Initially preserve literal behavior for every register assignment.
			for j := 10 + width; j < 10+3*width; j++ {
				m.Weights[h*m.inputs()+j] = 0
			}
			m.Weights[m.bias()+h] = parent.Weights[RejectBias+h]
		}
		copy(m.Weights[m.output():], parent.Weights[RejectOutput:])
	}
	return m, nil
}

// Registers are positional: first bit is A, second B, and so forth.
func ParseRegister(text string, width int) ([]int, error) {
	if width < 1 || width > MaxRegisterWidth || len(text) != width {
		return nil, fmt.Errorf("supply exactly %d register bits in A-first order", width)
	}
	r := make([]int, width)
	for i, c := range []byte(text) {
		if c != '0' && c != '1' {
			return nil, fmt.Errorf("register values must be 0 or 1")
		}
		r[i] = int(c - '0')
	}
	return r, nil
}

func RegisterText(register []int) string {
	b := make([]byte, len(register))
	for i, v := range register {
		b[i] = byte('0' + v)
	}
	return string(b)
}

func registerAssignment(width, value int) []int {
	r := make([]int, width)
	for i := range r {
		r[i] = (value >> (width - 1 - i)) & 1
	}
	return r
}

func validateRegister(register []int, width int) error {
	if len(register) != width {
		return fmt.Errorf("register requires exactly %d bits (A through %c)", width, 'A'+width-1)
	}
	for _, v := range register {
		if v != 0 && v != 1 {
			return fmt.Errorf("register values must be 0 or 1")
		}
	}
	return nil
}

func (m *NamedStack) input(token int, top [4]int, register []int) []int {
	x := make([]int, 0, 5+m.Width)
	x = append(x, token)
	for i, v := range register {
		x = append(x, 10+m.Width+2*i+v)
	}
	for i, v := range top {
		x = append(x, m.stackOffset()+8*i+v)
	}
	return x
}

func (m *NamedStack) classify(x []int) ([]float64, []float64, int) {
	h := make([]float64, StackHidden)
	for i := range h {
		z := m.Weights[m.bias()+i]
		for _, j := range x {
			z += m.Weights[i*m.inputs()+j]
		}
		h[i] = math.Tanh(z)
	}
	p := make([]float64, RejectActions)
	largest := math.Inf(-1)
	for a := range p {
		z := m.Weights[m.outputBias()+a]
		for i, v := range h {
			z += m.Weights[m.output()+a*StackHidden+i] * v
		}
		p[a] = z
		largest = math.Max(largest, z)
	}
	total := 0.0
	for a := range p {
		p[a] = math.Exp(p[a] - largest)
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

func (m *NamedStack) gradient(x []int, target int) ([]float64, float64) {
	h, p, _ := m.classify(x)
	g := make([]float64, m.parameters())
	var dh [StackHidden]float64
	for a, prob := range p {
		d := prob
		if a == target {
			d--
		}
		g[m.outputBias()+a] = d
		for i, v := range h {
			g[m.output()+a*StackHidden+i] = d * v
			dh[i] += d * m.Weights[m.output()+a*StackHidden+i]
		}
	}
	for i, v := range h {
		d := dh[i] * (1 - v*v)
		g[m.bias()+i] = d
		for _, j := range x {
			g[i*m.inputs()+j] += d
		}
	}
	return g, -math.Log(p[target])
}

func (m *NamedStack) Run(program string, register []int, record bool) (StackTrace, error) {
	tr := StackTrace{Program: program, Output: -1}
	if err := validateRegister(register, m.Width); err != nil {
		return tr, err
	}
	if len(m.Weights) != m.parameters() {
		return tr, fmt.Errorf("invalid named-model dimensions")
	}
	for _, c := range []byte(program) {
		if c >= 'A' && c <= 'Z' && int(c-'A') >= m.Width {
			return tr, fmt.Errorf("input %c is outside this model's A-%c register", c, 'A'+m.Width-1)
		}
	}
	return runStackMachine(program, record, m.Width, func(token int, top [4]int) ([]int, []float64, []float64, int) {
		x := m.input(token, top, register)
		h, p, a := m.classify(x)
		return x, h, p, a
	})
}

func ReadNamedStack(path string) (*NamedStack, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var m NamedStack
	if err = json.Unmarshal(raw, &m); err != nil {
		return nil, err
	}
	if err = m.validate(); err != nil {
		return nil, err
	}
	return &m, nil
}

func InspectNamedStack(path, program string, register []int) (StackInspection, error) {
	m, err := ReadNamedStack(path)
	if err != nil {
		return StackInspection{}, err
	}
	if err = validateRegister(register, m.Width); err != nil {
		return StackInspection{}, err
	}
	tr, runErr := m.Run(program, register, true)
	result := StackInspection{Architecture: "action-supervised neural stack with learned named-input lookup", ParameterCount: m.parameters(), Weights: m.Weights, Trace: tr, StackSymbols: StackSymbols + ".", InputOffset: m.stackOffset(), SlotWidth: 8, RejectCapable: true, Register: register, RegisterWidth: m.Width,
		Blocks: []ParameterBlock{{"input_to_hidden", 0, StackHidden, m.inputs()}, {"hidden_bias", m.bias(), StackHidden, 1}, {"hidden_to_action", m.output(), RejectActions, StackHidden}, {"action_bias", m.outputBias(), RejectActions, 1}}}
	if runErr != nil {
		result.ExecutionError = runErr.Error()
	}
	// Wiring only. Parsing cannot supply or correct the model's answer.
	if c, err := ParseNamedCircuit(program, m.Width); err == nil {
		result.Circuit = &c
	} else {
		result.CircuitError = err.Error()
	}
	return result, nil
}

func WriteNamedStackTrace(path, program, register, output string) error {
	m, err := ReadNamedStack(path)
	if err != nil {
		return err
	}
	bits, err := ParseRegister(register, m.Width)
	if err != nil {
		return err
	}
	result, err := InspectNamedStack(path, program, bits)
	if err != nil {
		return err
	}
	return writeStackInspection(result, program, output)
}
