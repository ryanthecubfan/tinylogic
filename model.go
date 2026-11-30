package main

import (
	"fmt"
	"math"
	"math/rand"
)

const (
	Alphabet        = "01&|!()>."
	Inputs          = 9
	Hidden          = 55
	Outputs         = 8
	RecurrentStart  = Hidden * Inputs
	BiasStart       = RecurrentStart + Hidden*Hidden
	OutputStart     = BiasStart + Hidden
	OutputBiasStart = OutputStart + Outputs*Hidden
	Parameters      = OutputBiasStart + Outputs
)

type Model struct {
	Weights []float64 `json:"weights"`
}

type ParameterBlock struct {
	Name    string `json:"name"`
	Offset  int    `json:"offset"`
	Rows    int    `json:"rows"`
	Columns int    `json:"columns"`
}

func Blocks() []ParameterBlock {
	return []ParameterBlock{{"input_to_memory", 0, Hidden, Inputs}, {"memory_to_memory", RecurrentStart, Hidden, Hidden}, {"memory_bias", BiasStart, Hidden, 1}, {"memory_to_output", OutputStart, Outputs, Hidden}, {"output_bias", OutputBiasStart, Outputs, 1}}
}

func NewModel(seed int64) *Model {
	r := rand.New(rand.NewSource(seed))
	m := &Model{Weights: make([]float64, Parameters)}
	for _, b := range Blocks() {
		if b.Columns == 1 {
			continue
		}
		limit := math.Sqrt(6 / float64(b.Rows+b.Columns))
		for i := 0; i < b.Rows*b.Columns; i++ {
			m.Weights[b.Offset+i] = (2*r.Float64() - 1) * limit
		}
	}
	return m
}

func copyValues(x []float64) []float64 { return append([]float64(nil), x...) }

type ForwardStep struct {
	Index           int         `json:"index"`
	Symbol          string      `json:"symbol"`
	Token           int         `json:"token"`
	Before          []float64   `json:"memory_before"`
	Preactivation   []float64   `json:"preactivation"`
	After           []float64   `json:"memory_after"`
	RouterLogits    []float64   `json:"router_logits,omitempty"`
	NaturalRouting  []float64   `json:"natural_routing,omitempty"`
	Routing         []float64   `json:"routing,omitempty"`
	RoutingOverride string      `json:"routing_override,omitempty"`
	ExpertZ         [][]float64 `json:"expert_preactivations,omitempty"`
	ExpertValues    [][]float64 `json:"expert_proposals,omitempty"`
}

type ForwardPass struct {
	Steps         []ForwardStep `json:"steps"`
	Logits        []float64     `json:"logits"`
	Probabilities []float64     `json:"probabilities"`
	Intervention  *Intervention `json:"intervention,omitempty"`
}

func (m *Model) Forward(program string) (ForwardPass, error) {
	if m.IsMoE() {
		return m.forwardMoE(program, nil)
	}
	p := ForwardPass{Logits: make([]float64, Outputs), Probabilities: make([]float64, Outputs)}
	h := make([]float64, Hidden)
	for t, c := range []byte(program) {
		token := -1
		for i := range Alphabet {
			if Alphabet[i] == c {
				token = i
				break
			}
		}
		if token < 0 {
			return p, fmt.Errorf("unknown symbol %q at %d", c, t)
		}
		z, next := make([]float64, Hidden), make([]float64, Hidden)
		for i := 0; i < Hidden; i++ {
			z[i] = m.Weights[i*Inputs+token] + m.Weights[BiasStart+i]
			for j := 0; j < Hidden; j++ {
				z[i] += m.Weights[RecurrentStart+i*Hidden+j] * h[j]
			}
			next[i] = math.Tanh(z[i])
		}
		p.Steps = append(p.Steps, ForwardStep{Index: t, Symbol: string(c), Token: token, Before: copyValues(h), Preactivation: z, After: next})
		h = next
	}
	for k := 0; k < Outputs; k++ {
		z := m.Weights[OutputBiasStart+k]
		for j := 0; j < Hidden; j++ {
			z += m.Weights[OutputStart+k*Hidden+j] * h[j]
		}
		p.Logits[k] = z
		p.Probabilities[k] = 1 / (1 + math.Exp(-z))
	}
	return p, nil
}

// Mean binary cross entropy over used outputs, evaluated stably from logits.
func Loss(p ForwardPass, target []int) float64 {
	loss := 0.0
	for k, y := range target {
		z := p.Logits[k]
		loss += math.Max(z, 0) - z*float64(y) + math.Log1p(math.Exp(-math.Abs(z)))
	}
	return loss / float64(len(target))
}

type BackwardStep struct {
	Index                  int         `json:"forward_index"`
	Symbol                 string      `json:"symbol"`
	MemoryGradient         []float64   `json:"memory_gradient"`
	PreactivationGradient  []float64   `json:"preactivation_gradient"`
	PreviousMemoryGradient []float64   `json:"previous_memory_gradient"`
	WeightContribution     []float64   `json:"weight_gradient_contribution"`
	RouterGradient         []float64   `json:"router_logit_gradient,omitempty"`
	ExpertGradient         [][]float64 `json:"expert_preactivation_gradient,omitempty"`
}

type BackwardPass struct {
	LogitGradient      []float64      `json:"logit_gradient"`
	OutputContribution []float64      `json:"output_weight_gradient_contribution"`
	Steps              []BackwardStep `json:"steps_reverse_order"`
	Gradient           []float64      `json:"total_weight_gradient"`
}

func (m *Model) Backward(p ForwardPass, target []int) BackwardPass {
	return m.backward(p, target, true)
}

// Training uses the same equations without allocating full per-character weight grids.
func (m *Model) backward(p ForwardPass, target []int, record bool) BackwardPass {
	if m.IsMoE() {
		return m.backwardMoE(p, target, record)
	}
	b := BackwardPass{LogitGradient: make([]float64, Outputs), OutputContribution: make([]float64, Parameters), Gradient: make([]float64, Parameters)}
	h := p.Steps[len(p.Steps)-1].After
	dh := make([]float64, Hidden)
	for k, y := range target {
		dz := (p.Probabilities[k] - float64(y)) / float64(len(target))
		b.LogitGradient[k] = dz
		b.OutputContribution[OutputBiasStart+k] = dz
		for j := 0; j < Hidden; j++ {
			b.OutputContribution[OutputStart+k*Hidden+j] = dz * h[j]
			dh[j] += m.Weights[OutputStart+k*Hidden+j] * dz
		}
	}
	copy(b.Gradient, b.OutputContribution)
	for t := len(p.Steps) - 1; t >= 0; t-- {
		s := p.Steps[t]
		dz, next := make([]float64, Hidden), make([]float64, Hidden)
		contribution := b.Gradient
		if record {
			contribution = make([]float64, Parameters)
		}
		for i := 0; i < Hidden; i++ {
			dz[i] = dh[i] * (1 - s.After[i]*s.After[i])
			contribution[i*Inputs+s.Token] += dz[i]
			contribution[BiasStart+i] += dz[i]
			for j := 0; j < Hidden; j++ {
				contribution[RecurrentStart+i*Hidden+j] += dz[i] * s.Before[j]
				next[j] += m.Weights[RecurrentStart+i*Hidden+j] * dz[i]
			}
		}
		if record {
			for i, v := range contribution {
				b.Gradient[i] += v
			}
			b.Steps = append(b.Steps, BackwardStep{Index: t, Symbol: s.Symbol, MemoryGradient: copyValues(dh), PreactivationGradient: dz, PreviousMemoryGradient: next, WeightContribution: contribution})
		}
		dh = next
	}
	return b
}
