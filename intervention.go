package main

import "fmt"

type InterventionResult struct {
	Baseline         Trace        `json:"baseline"`
	Intervention     Intervention `json:"intervention"`
	Forward          ForwardPass  `json:"forward"`
	Loss             float64      `json:"loss"`
	ProbabilityDelta float64      `json:"probability_delta"`
}

func (m *Manager) Intervene(program, id, file string, v Intervention) (InterventionResult, error) {
	result := InterventionResult{}
	base, err := m.Inspect(program, id, file)
	if err != nil {
		return result, err
	}
	model := &Model{Weights: base.WeightsBefore}
	if !model.IsMoE() {
		return result, fmt.Errorf("router interventions require a MoE checkpoint")
	}
	if err = validateIntervention(&v, len(program)); err != nil {
		return result, err
	}
	p, err := model.forwardMoE(program, &v)
	if err != nil {
		return result, err
	}
	return InterventionResult{base, v, p, Loss(p, base.Targets), p.Probabilities[0] - base.Forward.Probabilities[0]}, nil
}
