package main

import (
	"fmt"
	"math"
	"math/rand"
	"strings"
)

// A separate raw-character baseline. No parser, action policy, or discrete VM.
// Registers are visible at every step, as in the named stack controller.
const NamedRNNArchitecture = "named-raw-rnn-v1"
const NamedRNNInputs = 34 // 18 raw token categories plus 8 x 2 register bits

type NamedRNN struct {
	Architecture string    `json:"architecture"`
	Hidden       int       `json:"hidden"`
	Weights      []float64 `json:"weights"`
}

func (m *NamedRNN) recurrent() int  { return NamedRNNInputs * m.Hidden }
func (m *NamedRNN) bias() int       { return m.recurrent() + m.Hidden*m.Hidden }
func (m *NamedRNN) output() int     { return m.bias() + m.Hidden }
func (m *NamedRNN) parameters() int { return m.output() + m.Hidden + 1 }

func NewNamedRNN(hidden int, seed int64) *NamedRNN {
	m := &NamedRNN{Architecture: NamedRNNArchitecture, Hidden: hidden}
	m.Weights = make([]float64, m.parameters())
	r := rand.New(rand.NewSource(seed))
	for i := 0; i < m.bias(); i++ {
		columns := hidden
		if i < m.recurrent() {
			columns = NamedRNNInputs
		}
		m.Weights[i] = (2*r.Float64() - 1) * math.Sqrt(6/float64(columns+hidden))
	}
	for i := m.output(); i < m.parameters()-1; i++ {
		m.Weights[i] = (2*r.Float64() - 1) * math.Sqrt(6/float64(hidden+1))
	}
	return m
}

func (m *NamedRNN) validate() error {
	if m.Architecture != NamedRNNArchitecture || m.Hidden < 1 || m.Hidden > 128 || len(m.Weights) != m.parameters() {
		return fmt.Errorf("invalid named RNN dimensions")
	}
	for _, w := range m.Weights {
		if math.IsInf(w, 0) || math.IsNaN(w) {
			return fmt.Errorf("nonfinite weight")
		}
	}
	return nil
}

type NamedRNNStep struct {
	Token  int       `json:"token"`
	X      []int     `json:"active_inputs"`
	Before []float64 `json:"before"`
	After  []float64 `json:"after"`
}
type NamedRNNPass struct {
	Steps       []NamedRNNStep `json:"steps"`
	Logit       float64        `json:"logit"`
	Probability float64        `json:"probability"`
}

func (m *NamedRNN) Forward(program string, register []int) (NamedRNNPass, error) {
	var p NamedRNNPass
	if err := validateRegister(register, 8); err != nil {
		return p, err
	}
	if len(program) > 4096 {
		return p, fmt.Errorf("input exceeds 4096-byte safety limit")
	}
	h := make([]float64, m.Hidden)
	for at := 0; at <= len(program); at++ {
		token := 9
		if at < len(program) {
			token = strings.IndexByte(MoEAlphabet, program[at])
			if token < 0 {
				if program[at] >= 'A' && program[at] <= 'H' {
					token = 10 + int(program[at]-'A')
				} else {
					return p, fmt.Errorf("unknown raw character at %d", at)
				}
			}
		}
		x := []int{token}
		for i, b := range register {
			x = append(x, 18+2*i+b)
		}
		next := make([]float64, m.Hidden)
		for i := range next {
			z := m.Weights[m.bias()+i]
			for _, j := range x {
				z += m.Weights[i*NamedRNNInputs+j]
			}
			for j, v := range h {
				z += m.Weights[m.recurrent()+i*m.Hidden+j] * v
			}
			next[i] = math.Tanh(z)
		}
		p.Steps = append(p.Steps, NamedRNNStep{token, x, h, next})
		h = next
	}
	z := m.Weights[m.parameters()-1]
	for i, v := range h {
		z += m.Weights[m.output()+i] * v
	}
	p.Logit = z
	if z >= 0 {
		p.Probability = 1 / (1 + math.Exp(-z))
	} else {
		v := math.Exp(z)
		p.Probability = v / (1 + v)
	}
	return p, nil
}

func namedRNNLoss(p NamedRNNPass, target int) float64 {
	return math.Max(p.Logit, 0) - p.Logit*float64(target) + math.Log1p(math.Exp(-math.Abs(p.Logit)))
}

// Backpropagation through EVERY continuous memory update, with only a final
// answer loss. The backward pass receives no intermediate targets.
func (m *NamedRNN) Backward(p NamedRNNPass, target int, g []float64, scale float64) {
	dz := (p.Probability - float64(target)) * scale
	g[m.parameters()-1] += dz
	h := p.Steps[len(p.Steps)-1].After
	dh := make([]float64, m.Hidden)
	for i, v := range h {
		g[m.output()+i] += dz * v
		dh[i] = dz * m.Weights[m.output()+i]
	}
	for at := len(p.Steps) - 1; at >= 0; at-- {
		s := p.Steps[at]
		prev := make([]float64, m.Hidden)
		for i, h := range s.After {
			d := dh[i] * (1 - h*h)
			g[m.bias()+i] += d
			for _, j := range s.X {
				g[i*NamedRNNInputs+j] += d
			}
			for j, v := range s.Before {
				g[m.recurrent()+i*m.Hidden+j] += d * v
				prev[j] += m.Weights[m.recurrent()+i*m.Hidden+j] * d
			}
		}
		dh = prev
	}
}
