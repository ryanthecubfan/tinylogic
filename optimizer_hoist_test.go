package main

import (
	"math"
	"math/rand"
	"reflect"
	"testing"
)

// Frozen pre-hoist arithmetic reference for exact trajectory comparisons.
func optimizerApplyReference(o *Optimizer, m *Model, g []float64) (delta []float64, norm, scale float64) {
	for _, v := range g {
		norm += v * v
	}
	norm = math.Sqrt(norm)
	scale = 1
	if o.Clip > 0 && norm > o.Clip {
		scale = o.Clip / norm
	}
	o.T++
	delta = make([]float64, len(m.Weights))
	for i, raw := range g {
		v := raw * scale
		if o.Kind == "adam" {
			o.M[i] = .9*o.M[i] + .1*v
			o.V[i] = .999*o.V[i] + .001*v*v
			v = (o.M[i] / (1 - math.Pow(.9, float64(o.T)))) / (math.Sqrt(o.V[i]/(1-math.Pow(.999, float64(o.T)))) + 1e-8)
		}
		delta[i] = -o.Rate * v
		m.Weights[i] += delta[i]
	}
	return
}

func TestOptimizerHoistExact(t *testing.T) {
	r := rand.New(rand.NewSource(119001))
	for _, kind := range []string{"adam", "sgd"} {
		for _, start := range []int{0, 17, 20000, 150000} {
			a := OptimizerForSize(kind, .00003, 30393)
			a.T = start
			b := a.Clone()
			x := Model{Weights: make([]float64, 30393)}
			y := Model{Weights: make([]float64, 30393)}
			for step := 0; step < 8; step++ {
				g := make([]float64, len(x.Weights))
				for i := range g {
					g[i] = r.NormFloat64()
				}
				d, n, s := a.Apply(&x, g)
				e, p, q := optimizerApplyReference(&b, &y, g)
				if !reflect.DeepEqual(d, e) || n != p || s != q || !reflect.DeepEqual(a, b) || !reflect.DeepEqual(x, y) {
					t.Fatal("optimizer trajectory changed", kind, start, step)
				}
			}
		}
	}
}

func BenchmarkOptimizerHoist(b *testing.B) {
	for _, name := range []string{"reference", "hoisted"} {
		b.Run(name, func(b *testing.B) {
			o := OptimizerForSize("adam", .00003, 30393)
			m := Model{Weights: make([]float64, 30393)}
			g := make([]float64, 30393)
			for i := range g {
				g[i] = .03
			}
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if name == "reference" {
					optimizerApplyReference(&o, &m, g)
				} else {
					o.Apply(&m, g)
				}
			}
		})
	}
}
