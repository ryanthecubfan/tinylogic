package main

import "math"

// All state is serialized, so resume preserves the exact optimizer trajectory.
type Optimizer struct {
	Kind string    `json:"kind"`
	Rate float64   `json:"rate"`
	Clip float64   `json:"clip"`
	T    int       `json:"step"`
	M    []float64 `json:"first_moment"`
	V    []float64 `json:"second_moment"`
}

func NewOptimizer(kind string, rate float64) Optimizer {
	return OptimizerForSize(kind, rate, Parameters)
}

func OptimizerForSize(kind string, rate float64, size int) Optimizer {
	return Optimizer{Kind: kind, Rate: rate, Clip: 1, M: make([]float64, size), V: make([]float64, size)}
}

func (o Optimizer) Clone() Optimizer { o.M = copyValues(o.M); o.V = copyValues(o.V); return o }

func (o *Optimizer) Apply(m *Model, g []float64) (delta []float64, norm, scale float64) {
	for _, v := range g {
		norm += v * v
	}
	norm = math.Sqrt(norm)
	scale = 1
	if o.Clip > 0 && norm > o.Clip {
		scale = o.Clip / norm
	}
	o.T++
	// These bias corrections are shared by every parameter in this update.
	// Hoisting them preserves arithmetic while avoiding two Pow calls per weight.
	correctionM, correctionV := 1.0, 1.0
	if o.Kind == "adam" {
		correctionM = 1 - math.Pow(0.9, float64(o.T))
		correctionV = 1 - math.Pow(0.999, float64(o.T))
	}
	delta = make([]float64, len(m.Weights))
	for i, raw := range g {
		v := raw * scale
		if o.Kind == "adam" {
			o.M[i] = 0.9*o.M[i] + 0.1*v
			o.V[i] = 0.999*o.V[i] + 0.001*v*v
			v = (o.M[i] / correctionM) / (math.Sqrt(o.V[i]/correctionV) + 1e-8)
		}
		delta[i] = -o.Rate * v
		m.Weights[i] += delta[i]
	}
	return
}

// Preview is an isolated, fully recorded hypothetical update from a checkpoint.
// It never modifies the real training model or its optimizer.
func Preview(m *Model, opt Optimizer, program string, seed int64, step int, source string) (Trace, error) {
	target, err := Evaluate(program)
	return previewTargets(m, opt, program, seed, step, source, target, err)
}

func PreviewSingle(m *Model, opt Optimizer, program string, seed int64, step int, source string) (Trace, error) {
	target, err := EvaluateSingle(program)
	return previewTargets(m, opt, program, seed, step, source, target, err)
}

func previewTargets(m *Model, opt Optimizer, program string, seed int64, step int, source string, target []int, err error) (Trace, error) {
	if err != nil {
		return Trace{}, err
	}
	model := &Model{Weights: copyValues(m.Weights)}
	before := opt.Clone()
	opt = opt.Clone()
	p, err := model.Forward(program)
	if err != nil {
		return Trace{}, err
	}
	tr := Trace{Schema: "tiny-logic.trace.v2", Seed: seed, Program: program, Alphabet: model.Alphabet(), ParameterCount: len(model.Weights), Blocks: model.Layout(), Targets: make([]int, model.OutputCount()), Mask: make([]bool, model.OutputCount()), LearningRate: opt.Rate, WeightsBefore: copyValues(model.Weights), Forward: p, LossBefore: Loss(p, target), Backward: model.Backward(p, target), Source: source, Step: step, Optimizer: opt.Kind, OptimizerBefore: &before}
	copy(tr.Targets, target)
	for k := range target {
		tr.Mask[k] = true
	}
	tr.Delta, tr.GradientNorm, tr.ClipScale = opt.Apply(model, tr.Backward.Gradient)
	tr.WeightsAfter = copyValues(model.Weights)
	tr.OptimizerAfter = &opt
	after, _ := model.Forward(program)
	tr.LossAfter = Loss(after, target)
	tr.ProbabilitiesAfter = after.Probabilities
	return tr, nil
}
