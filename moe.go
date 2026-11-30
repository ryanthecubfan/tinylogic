package main

import (
	"fmt"
	"math"
	"math/rand"
	"strings"
)

const (
	MoEAlphabet     = "01&|!()."
	MoEInputs       = 8
	Experts         = 4
	ExpertSize      = Hidden*MoEInputs + Hidden*Hidden + Hidden
	RouterStart     = Experts * ExpertSize
	RouterRecurrent = RouterStart + Experts*MoEInputs
	RouterBias      = RouterRecurrent + Experts*Hidden
	MoEOutput       = RouterBias + Experts
	MoEOutputBias   = MoEOutput + Hidden
	MoEParameters   = MoEOutputBias + 1
)

type Intervention struct {
	Mode      string `json:"mode"`
	Expert    int    `json:"expert"`
	At        int    `json:"at"`                  // -1 means every character; otherwise zero-based.
	Positions []int  `json:"positions,omitempty"` // If nonempty, overrides At.
}

func (v *Intervention) applies(at int) bool {
	if v == nil {
		return false
	}
	if len(v.Positions) == 0 {
		return v.At == -1 || v.At == at
	}
	for _, p := range v.Positions {
		if p == at {
			return true
		}
	}
	return false
}

func (m *Model) IsMoE() bool { return len(m.Weights) == MoEParameters }
func (m *Model) Alphabet() string {
	if m.IsMoE() {
		return MoEAlphabet
	}
	return Alphabet
}
func (m *Model) OutputCount() int {
	if m.IsMoE() {
		return 1
	}
	return Outputs
}
func (m *Model) Layout() []ParameterBlock {
	if m.IsMoE() {
		return MoEBlocks()
	}
	return Blocks()
}
func ModelForConfig(c Config) *Model {
	if c.Architecture == "moe" {
		return NewMoE(c.Seed)
	}
	return NewModel(c.Seed)
}
func CountForConfig(c Config) int {
	if c.Architecture == "moe" {
		return MoEParameters
	}
	return Parameters
}

func MoEBlocks() []ParameterBlock {
	b := []ParameterBlock{}
	for e := 0; e < Experts; e++ {
		o := e * ExpertSize
		b = append(b, ParameterBlock{fmt.Sprintf("expert_%d_input", e), o, Hidden, MoEInputs}, ParameterBlock{fmt.Sprintf("expert_%d_recurrent", e), o + Hidden*MoEInputs, Hidden, Hidden}, ParameterBlock{fmt.Sprintf("expert_%d_bias", e), o + Hidden*MoEInputs + Hidden*Hidden, Hidden, 1})
	}
	return append(b, ParameterBlock{"router_input", RouterStart, Experts, MoEInputs}, ParameterBlock{"router_recurrent", RouterRecurrent, Experts, Hidden}, ParameterBlock{"router_bias", RouterBias, Experts, 1}, ParameterBlock{"output_weights", MoEOutput, 1, Hidden}, ParameterBlock{"output_bias", MoEOutputBias, 1, 1})
}

func NewMoE(seed int64) *Model {
	m := &Model{Weights: make([]float64, MoEParameters)}
	r := rand.New(rand.NewSource(seed))
	for _, b := range MoEBlocks() {
		if strings.HasSuffix(b.Name, "bias") {
			continue
		}
		limit := math.Sqrt(6 / float64(b.Rows+b.Columns))
		for i := 0; i < b.Rows*b.Columns; i++ {
			m.Weights[b.Offset+i] = (2*r.Float64() - 1) * limit
		}
	}
	return m
}

func validateIntervention(v *Intervention, n int) error {
	if v == nil {
		return nil
	}
	if v.Mode != "none" && v.Mode != "disable" && v.Mode != "force" && v.Mode != "uniform" {
		return fmt.Errorf("unknown intervention")
	}
	if v.At < -1 || v.At >= n {
		return fmt.Errorf("intervention character is outside program")
	}
	if v.Expert < 0 || v.Expert >= Experts {
		return fmt.Errorf("expert must be 0–3")
	}
	seen := map[int]bool{}
	for _, at := range v.Positions {
		if at < 0 || at >= n || seen[at] {
			return fmt.Errorf("invalid or repeated intervention position")
		}
		seen[at] = true
	}
	return nil
}

func (m *Model) forwardMoE(program string, intervention *Intervention) (ForwardPass, error) {
	p := ForwardPass{Logits: make([]float64, 1), Probabilities: make([]float64, 1), Intervention: intervention}
	if len(program) == 0 {
		return p, fmt.Errorf("empty program")
	}
	if err := validateIntervention(intervention, len(program)); err != nil {
		return p, err
	}
	h := make([]float64, Hidden)
	for t, c := range []byte(program) {
		token := strings.IndexByte(MoEAlphabet, c)
		if token < 0 {
			return p, fmt.Errorf("unknown symbol %q at %d", c, t)
		}
		s := ForwardStep{Index: t, Symbol: string(c), Token: token, Before: copyValues(h), After: make([]float64, Hidden), RouterLogits: make([]float64, Experts), Routing: make([]float64, Experts), ExpertZ: make([][]float64, Experts), ExpertValues: make([][]float64, Experts)}
		maxLogit := math.Inf(-1)
		for e := 0; e < Experts; e++ {
			z := m.Weights[RouterStart+e*MoEInputs+token] + m.Weights[RouterBias+e]
			for j := 0; j < Hidden; j++ {
				z += m.Weights[RouterRecurrent+e*Hidden+j] * h[j]
			}
			s.RouterLogits[e] = z
			maxLogit = math.Max(maxLogit, z)
			s.ExpertZ[e] = make([]float64, Hidden)
			s.ExpertValues[e] = make([]float64, Hidden)
			o := e * ExpertSize
			for i := 0; i < Hidden; i++ {
				v := m.Weights[o+i*MoEInputs+token] + m.Weights[o+Hidden*MoEInputs+Hidden*Hidden+i]
				for j := 0; j < Hidden; j++ {
					v += m.Weights[o+Hidden*MoEInputs+i*Hidden+j] * h[j]
				}
				s.ExpertZ[e][i] = v
				s.ExpertValues[e][i] = math.Tanh(v)
			}
		}
		total := 0.0
		for e, z := range s.RouterLogits {
			s.Routing[e] = math.Exp(z - maxLogit)
			total += s.Routing[e]
		}
		for e := range s.Routing {
			s.Routing[e] /= total
		}
		s.NaturalRouting = copyValues(s.Routing)
		if v := intervention; v.applies(t) {
			s.RoutingOverride = v.Mode
			switch v.Mode {
			case "force":
				for e := range s.Routing {
					s.Routing[e] = 0
				}
				s.Routing[v.Expert] = 1
			case "uniform":
				for e := range s.Routing {
					s.Routing[e] = 1.0 / Experts
				}
			case "disable":
				// Recompute softmax over surviving logits, stable even if the
				// disabled expert originally had virtually all the probability.
				mx := math.Inf(-1)
				for e, z := range s.RouterLogits {
					if e != v.Expert {
						mx = math.Max(mx, z)
					}
				}
				tot := 0.0
				for e, z := range s.RouterLogits {
					s.Routing[e] = 0
					if e != v.Expert {
						s.Routing[e] = math.Exp(z - mx)
						tot += s.Routing[e]
					}
				}
				for e := range s.Routing {
					s.Routing[e] /= tot
				}
			}
		}
		for e, r := range s.Routing {
			for i, q := range s.ExpertValues[e] {
				s.After[i] += r * q
			}
		}
		p.Steps = append(p.Steps, s)
		h = s.After
	}
	z := m.Weights[MoEOutputBias]
	for j, v := range h {
		z += m.Weights[MoEOutput+j] * v
	}
	p.Logits[0] = z
	p.Probabilities[0] = 1 / (1 + math.Exp(-z))
	return p, nil
}

func (m *Model) backwardMoE(p ForwardPass, target []int, record bool) BackwardPass {
	b := BackwardPass{LogitGradient: make([]float64, 1), OutputContribution: make([]float64, MoEParameters), Gradient: make([]float64, MoEParameters)}
	dz := p.Probabilities[0] - float64(target[0])
	b.LogitGradient[0] = dz
	b.OutputContribution[MoEOutputBias] = dz
	dh := make([]float64, Hidden)
	for j, v := range p.Steps[len(p.Steps)-1].After {
		b.OutputContribution[MoEOutput+j] = dz * v
		dh[j] = dz * m.Weights[MoEOutput+j]
	}
	copy(b.Gradient, b.OutputContribution)
	for t := len(p.Steps) - 1; t >= 0; t-- {
		s := p.Steps[t]
		dg := make([]float64, Experts)
		dr := make([]float64, Experts)
		ez := make([][]float64, Experts)
		next := make([]float64, Hidden)
		avg := 0.0
		for e := 0; e < Experts; e++ {
			for i, q := range s.ExpertValues[e] {
				dg[e] += dh[i] * q
			}
			avg += s.Routing[e] * dg[e]
		}
		contribution := b.Gradient
		if record {
			contribution = make([]float64, MoEParameters)
		}
		for e := 0; e < Experts; e++ {
			dr[e] = s.Routing[e] * (dg[e] - avg)
			if s.RoutingOverride == "force" || s.RoutingOverride == "uniform" {
				dr[e] = 0
			}
			contribution[RouterStart+e*MoEInputs+s.Token] += dr[e]
			contribution[RouterBias+e] += dr[e]
			for j := 0; j < Hidden; j++ {
				contribution[RouterRecurrent+e*Hidden+j] += dr[e] * s.Before[j]
				next[j] += dr[e] * m.Weights[RouterRecurrent+e*Hidden+j]
			}
			ez[e] = make([]float64, Hidden)
			o := e * ExpertSize
			for i, q := range s.ExpertValues[e] {
				d := dh[i] * s.Routing[e] * (1 - q*q)
				ez[e][i] = d
				contribution[o+i*MoEInputs+s.Token] += d
				contribution[o+Hidden*MoEInputs+Hidden*Hidden+i] += d
				for j := 0; j < Hidden; j++ {
					contribution[o+Hidden*MoEInputs+i*Hidden+j] += d * s.Before[j]
					next[j] += d * m.Weights[o+Hidden*MoEInputs+i*Hidden+j]
				}
			}
		}
		if record {
			for i, v := range contribution {
				b.Gradient[i] += v
			}
			b.Steps = append(b.Steps, BackwardStep{Index: t, Symbol: s.Symbol, MemoryGradient: copyValues(dh), PreviousMemoryGradient: next, WeightContribution: contribution, RouterGradient: dr, ExpertGradient: ez})
		}
		dh = next
	}
	return b
}
