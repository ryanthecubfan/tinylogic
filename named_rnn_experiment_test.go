package main

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"reflect"
	"testing"
	"time"
)

func TestNamedRNNGradient(t *testing.T) {
	m := NewNamedRNN(64, 1)
	if m.parameters() != 6401 {
		t.Fatal("wrong size")
	}
	p, err := m.Forward("(!(A&B)).", registerAssignment(8, 129))
	if err != nil {
		t.Fatal(err)
	}
	g := make([]float64, m.parameters())
	m.Backward(p, 1, g, 1)
	loss := func() float64 {
		p, err := m.Forward("(!(A&B)).", registerAssignment(8, 129))
		if err != nil {
			t.Fatal(err)
		}
		return namedRNNLoss(p, 1)
	}
	for i, w := range m.Weights {
		m.Weights[i] = w + 1e-5
		plus := loss()
		m.Weights[i] = w - 1e-5
		minus := loss()
		m.Weights[i] = w
		if math.Abs((plus-minus)/2e-5-g[i]) > 1e-7 {
			t.Fatal("RNN gradient", i)
		}
	}
	before := copyValues(m.Weights)
	g = make([]float64, m.parameters())
	m.Backward(p, 0, g, 1)
	after, err := m.Forward("(!(A&B)).", registerAssignment(8, 129))
	if err != nil || !reflect.DeepEqual(before, m.Weights) || !reflect.DeepEqual(p, after) {
		t.Fatal("backward changed forward state or weights")
	}
}

type namedRNNScore struct {
	Count    int         `json:"count"`
	Correct  int         `json:"correct"`
	Errors   int         `json:"runtime_errors"`
	Loss     float64     `json:"mean_loss"`
	Failures []NamedCase `json:"failures"`
}

func scoreNamedRNN(m *NamedRNN, rows []NamedCase) namedRNNScore {
	s := namedRNNScore{Count: len(rows), Failures: []NamedCase{}}
	for _, e := range rows {
		reg, _ := ParseRegister(e.Register, 8)
		p, err := m.Forward(e.Program, reg)
		y := 0
		if p.Logit >= 0 {
			y = 1
		}
		if err == nil {
			s.Loss += namedRNNLoss(p, e.Target)
		} else {
			s.Errors++
		}
		if err == nil && y == e.Target {
			s.Correct++
		} else {
			s.Failures = append(s.Failures, e)
		}
	}
	if s.Count > 0 {
		s.Loss /= float64(s.Count)
	}
	return s
}
func namedRNNScores(m *NamedRNN, rows []NamedCase) map[string]namedRNNScore {
	groups := map[string][]NamedCase{"all": rows}
	for _, e := range rows {
		groups[e.Group] = append(groups[e.Group], e)
	}
	result := map[string]namedRNNScore{}
	for k, rows := range groups {
		s := scoreNamedRNN(m, rows)
		if len(s.Failures) > 20 {
			s.Failures = s.Failures[:20]
		}
		result[k] = s
	}
	return result
}

func TestRunNamedRNN(t *testing.T) {
	if os.Getenv("GODELQUARK_NAMED_RNN") != "1" {
		t.Skip("explicit raw named RNN training")
	}
	compose := os.Getenv("GODELQUARK_RNN_COMPOSE") == "1"
	anneal := os.Getenv("GODELQUARK_RNN_ANNEAL") == "1"
	if anneal && !compose {
		t.Fatal("annealing follow-up requires composition protocol")
	}
	prefix := "named-raw-rnn-"
	if compose {
		prefix += "compose-"
	}
	if anneal {
		prefix += "anneal-"
	}
	root := filepath.Join("runs/iterations", prefix+time.Now().UTC().Format("20060102-150405.000000000"))
	if err := os.Mkdir(root, 0755); err != nil {
		t.Fatal(err)
	}
	save := func(name string, v any) {
		if err := writeJSON(filepath.Join(root, name), v); err != nil {
			t.Fatal(err)
		}
	}
	hash := func(p string) string {
		raw, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		return fmt.Sprintf("%x", sha256.Sum256(raw))
	}
	d := namedFinalDatasets()
	limits, seconds := []int{10000, 15000}, 120.0
	if compose {
		d = namedRNNCompositionData()
		limits = []int{15000, 15000}
		seconds = 180
	}
	if anneal {
		limits = []int{30000, 30000}
	}
	save("datasets.json", d)
	parents := map[string]string{}
	if compose {
		for seed := 1; seed <= 2; seed++ {
			p := fmt.Sprintf("runs/iterations/named-raw-rnn-20260906-044621.807713000/seed-%d/selected.json", seed)
			parents[p] = hash(p)
		}
	}
	save("config.json", map[string]any{"architecture": NamedRNNArchitecture, "parameters": 6401, "hidden": 64, "seeds": []int{1, 2}, "sampling_seed_base": 101200, "parents": parents, "composition": compose, "anneal": anneal, "supervision": "final-answer-only", "optimizer": "Adam", "rate": .001, "clip": 1, "batch": 32, "stage_limits": limits, "stage_seconds": seconds, "selection": "training correct then mean final loss", "dataset_sha256": hash(filepath.Join(root, "datasets.json")), "plan": "experiments/named-raw-rnn-plan.md"})
	preserved := map[string]string{}
	for _, pattern := range []string{"runs/iterations/*/selected.json", "runs/iterations/*/seed-*/selected.json"} {
		paths, _ := filepath.Glob(pattern)
		for _, p := range paths {
			preserved[p] = hash(p)
		}
	}
	save("preserved.json", preserved)
	sources := map[string]string{}
	for _, p := range []string{"named_rnn.go", "named_rnn_experiment_test.go", "named_rnn_composition_test.go", "named_final_experiment_test.go", "optimizer.go", "experiments/named-raw-rnn-plan.md"} {
		sources[p] = hash(p)
	}
	save("source-hashes.json", sources)
	t.Logf("ARTIFACTS %s", root)
	for seed := int64(1); seed <= 2; seed++ {
		dir := fmt.Sprintf("seed-%d", seed)
		if err := os.Mkdir(filepath.Join(root, dir), 0755); err != nil {
			t.Fatal(err)
		}
		m := NewNamedRNN(64, seed)
		if compose {
			p := fmt.Sprintf("runs/iterations/named-raw-rnn-20260906-044621.807713000/seed-%d/selected.json", seed)
			raw, err := os.ReadFile(p)
			if err != nil {
				t.Fatal(err)
			}
			if err := json.Unmarshal(raw, m); err != nil {
				t.Fatal(err)
			}
			if err := m.validate(); err != nil {
				t.Fatal(err)
			}
		}
		opt := OptimizerForSize("adam", .001, m.parameters())
		r := rand.New(rand.NewSource(101200 + seed))
		start := time.Now()
		minute, total := 1, 0
		checkpoint := func(name string, stage, step int) {
			save(filepath.Join(dir, name), map[string]any{"architecture": m.Architecture, "hidden": m.Hidden, "weights": m.Weights, "supervision": "final-answer-only", "optimizer": opt, "stage": stage, "step": step, "seconds": time.Since(start).Seconds()})
		}
		checkpoint("minute-000.json", 0, 0)
		f, err := os.OpenFile(filepath.Join(root, dir, "events.jsonl"), os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0644)
		if err != nil {
			t.Fatal(err)
		}
		enc := json.NewEncoder(f)
		summaries := []any{}
		for stage, pool := range d.Training {
			groups := []string{"lookup"}
			if stage == 1 {
				groups = append(groups, "not", "and", "or")
			}
			if compose {
				groups = []string{"lookup", "not", "and", "or", "nested2"}
				if stage == 1 {
					groups = append(groups, "nested34")
				}
			}
			ordinary, failed := map[string][2][]NamedCase{}, map[string][2][]NamedCase{}
			for _, e := range pool {
				b := ordinary[e.Group]
				b[e.Target] = append(b[e.Target], e)
				ordinary[e.Group] = b
			}
			begin := time.Now()
			steps, bestStep, streak := 0, 0, 0
			best := namedRNNScore{Correct: -1}
			var bestWeights []float64
			var bestOpt Optimizer
			check := func() {
				s := scoreNamedRNN(m, pool)
				failed = map[string][2][]NamedCase{}
				for _, e := range s.Failures {
					b := failed[e.Group]
					b[e.Target] = append(b[e.Target], e)
					failed[e.Group] = b
				}
				if s.Correct > best.Correct || s.Correct == best.Correct && s.Loss < best.Loss {
					best = s
					bestWeights = copyValues(m.Weights)
					bestOpt = opt.Clone()
					bestStep = steps
				}
				if s.Correct == s.Count {
					streak++
				} else {
					streak = 0
				}
				if err := enc.Encode(map[string]any{"stage": stage, "step": steps, "seconds": time.Since(start).Seconds(), "correct": s.Correct, "count": s.Count, "loss": s.Loss}); err != nil {
					t.Fatal(err)
				}
				t.Logf("RNN seed %d stage %d step %d %d/%d loss %.5f %.1fs", seed, stage, steps, s.Correct, s.Count, s.Loss, time.Since(begin).Seconds())
			}
			check()
			for steps < limits[stage] && time.Since(begin).Seconds() < seconds && streak < 2 {
				if anneal {
					opt.Rate = .001
					if steps >= 15000 {
						opt.Rate = .0002
					}
					if steps >= 25000 {
						opt.Rate = .00005
					}
				}
				g := make([]float64, m.parameters())
				for sample := 0; sample < 32; sample++ {
					kind := groups[(sample/2)%len(groups)]
					target := sample % 2
					b := ordinary[kind][target]
					if sample < 16 && len(failed[kind][target]) > 0 {
						b = failed[kind][target]
					}
					e := b[r.Intn(len(b))]
					reg, _ := ParseRegister(e.Register, 8)
					p, err := m.Forward(e.Program, reg)
					if err != nil {
						t.Fatal(err)
					}
					m.Backward(p, e.Target, g, 1.0/32)
				}
				_, norm, _ := opt.Apply(&Model{Weights: m.Weights}, g)
				if math.IsNaN(norm) || math.IsInf(norm, 0) {
					t.Fatal("nonfinite gradient")
				}
				steps++
				total++
				if steps%500 == 0 {
					check()
				}
				if total%5000 == 0 {
					checkpoint(fmt.Sprintf("step-%06d.json", total), stage, steps)
				}
				if time.Since(start).Seconds() >= float64(minute*60) {
					checkpoint(fmt.Sprintf("minute-%03d.json", minute), stage, steps)
					minute++
				}
			}
			promoted := streak >= 2
			if steps%500 != 0 {
				check()
			}
			checkpoint(fmt.Sprintf("stage-%d-last.json", stage), stage, steps)
			m.Weights = bestWeights
			opt = bestOpt
			checkpoint(fmt.Sprintf("stage-%d-selected.json", stage), stage, bestStep)
			summaries = append(summaries, map[string]any{"stage": stage, "steps": steps, "selected_step": bestStep, "seconds": time.Since(begin).Seconds(), "promoted": promoted, "correct": best.Correct, "count": best.Count})
			if !promoted {
				break
			}
		}
		checkpoint("selected.json", len(summaries)-1, opt.T)
		save(filepath.Join(dir, "training-results.json"), summaries)
		if err := f.Close(); err != nil {
			t.Fatal(err)
		}
	}
	results := map[string]any{}
	for seed := 1; seed <= 2; seed++ {
		name := fmt.Sprintf("seed-%d/selected.json", seed)
		raw, err := os.ReadFile(filepath.Join(root, name))
		if err != nil {
			t.Fatal(err)
		}
		var m NamedRNN
		if err := json.Unmarshal(raw, &m); err != nil {
			t.Fatal(err)
		}
		results[fmt.Sprint(seed)] = map[string]any{"training": namedRNNScores(&m, d.Training[1]), "validation": namedRNNScores(&m, d.HeldOut[1]), "composition": namedRNNScores(&m, d.Composition), "selected_sha256": hash(filepath.Join(root, name))}
		reg := registerAssignment(8, 128)
		trace, err := m.Forward("((A|B)&(!(A&B))).", reg)
		save(fmt.Sprintf("seed-%d/xor-trace.json", seed), map[string]any{"register": reg, "trace": trace, "error": fmt.Sprint(err)})
	}
	save("results.json", results)
	for p, want := range preserved {
		if hash(p) != want {
			t.Fatal("prior weights changed")
		}
	}
	save("preservation-verified.json", preserved)
	t.Logf("COMPLETE %s", root)
}
