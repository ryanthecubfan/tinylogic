package main

import (
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

type stackLesson struct {
	X      []int `json:"active_inputs"`
	Action int   `json:"action"`
}

// Teacher only. Never linked into NeuralStack.Run or production inference.
func stackLessons() []stackLesson {
	rows := []stackLesson{}
	for code := 0; code < 7*7*7*7; code++ {
		n := code
		var top [4]int
		for i := range top {
			top[i] = n % 7
			n /= 7
		}
		for token := 0; token < 6; token++ {
			rows = append(rows, stackLesson{stackInput(token, top), token})
		}
		if top[0] < 2 {
			rows = append(rows, stackLesson{stackInput(7, top), 10 + top[0]})
		}
	}
	for bit := 0; bit < 2; bit++ {
		for fourth := 0; fourth < 7; fourth++ {
			y, err := EvaluateSingle(fmt.Sprintf("(!%d).", bit))
			if err != nil {
				panic(err)
			}
			rows = append(rows, stackLesson{stackInput(6, [4]int{bit, 4, 5, fourth}), 6 + y[0]})
		}
	}
	for a := 0; a < 2; a++ {
		for b := 0; b < 2; b++ {
			for op := 2; op <= 3; op++ {
				y, err := EvaluateSingle(fmt.Sprintf("(%d%c%d).", a, StackSymbols[op], b))
				if err != nil {
					panic(err)
				}
				rows = append(rows, stackLesson{stackInput(6, [4]int{b, op, a, 5}), 8 + y[0]})
			}
		}
	}
	return rows
}

func stackLocalScore(m *NeuralStack, lessons []stackLesson) (int, float64) {
	errors := 0
	margin := 1.0
	for _, e := range lessons {
		_, p, action := m.classify(e.X)
		if action != e.Action {
			errors++
		}
		other := 0.0
		for a, v := range p {
			if a != e.Action {
				other = math.Max(other, v)
			}
		}
		margin = math.Min(margin, p[e.Action]-other)
	}
	return errors, margin
}

func scoreStack(m *NeuralStack, set EvaluationSet) ExperimentScore {
	s := ExperimentScore{Count: len(set.Examples), Failures: []Failure{}}
	for _, e := range set.Examples {
		tr, err := m.Run(e.Program, false)
		if err == nil && tr.Output == e.Targets[0] {
			s.Correct++
		} else {
			s.Failures = append(s.Failures, Failure{e.Program, e.Targets, []int{tr.Output}})
		}
	}
	return s
}

func TestStackLessonCoverage(t *testing.T) {
	rows := stackLessons()
	if len(rows) != 15114 {
		t.Fatalf("wrong local coverage: %d", len(rows))
	}
	seen := map[string]bool{}
	counts := make([]int, 12)
	for _, r := range rows {
		k := fmt.Sprint(r.X)
		if seen[k] {
			t.Fatal("duplicate local input")
		}
		seen[k] = true
		counts[r.Action]++
	}
	for _, n := range counts {
		if n == 0 {
			t.Fatal("untrained action")
		}
	}
}

func TestRunNeuralStack(t *testing.T) {
	if os.Getenv("GODELQUARK_STACK") != "1" {
		t.Skip("explicit local neural-stack training opt-in")
	}
	root := "runs/iterations"
	dir := filepath.Join(root, "neural-stack-"+time.Now().UTC().Format("20060102-150405"))
	if err := os.Mkdir(dir, 0755); err != nil {
		t.Fatal(err)
	}
	lessons := stackLessons()
	byAction := make([][]stackLesson, StackActions)
	for _, r := range lessons {
		byAction[r.Action] = append(byAction[r.Action], r)
	}
	excluded := map[string]bool{}
	sets := map[string]EvaluationSet{"original": MoEEvaluation(), "depth_stress": logicStressSet()}
	files, err := filepath.Glob(filepath.Join(root, "*", "*-evaluation.json"))
	if err != nil {
		t.Fatal(err)
	}
	for _, file := range files {
		raw, err := os.ReadFile(file)
		if err != nil {
			t.Fatal(err)
		}
		var set EvaluationSet
		if err = json.Unmarshal(raw, &set); err != nil {
			t.Fatal(err)
		}
		sets[filepath.Base(filepath.Dir(file))+"/"+filepath.Base(file)] = set
	}
	devFiles, err := filepath.Glob(filepath.Join(root, "*", "development.json"))
	if err != nil {
		t.Fatal(err)
	}
	for _, file := range devFiles {
		raw, err := os.ReadFile(file)
		if err != nil {
			t.Fatal(err)
		}
		var set EvaluationSet
		if err = json.Unmarshal(raw, &set); err != nil {
			t.Fatal(err)
		}
		sets[filepath.Base(filepath.Dir(file))+"/development"] = set
	}
	for _, set := range sets {
		for _, e := range set.Examples {
			excluded[localizationShape(strings.TrimSuffix(e.Program, "."))] = true
		}
	}
	fresh := freshLogicSet(91054, 32, 8, 12, excluded, "neural-stack-final-v1")
	sets["fresh_final"] = fresh
	for name, v := range map[string]any{"final-evaluation.json": fresh, "local-lessons.json": lessons, "config.json": map[string]any{"architecture": "teacher-supervised-neural-stack", "parameters": StackParameters, "seeds": []int{1, 2, 3}, "hidden": StackHidden, "max_seconds_per_seed": 180, "max_updates": 20000, "batch_size": 64, "rate": .001, "selection": "first zero local errors with minimum probability margin >= .05", "host": "local MacBook", "supplied": "generic stack, top four slots, twelve generic actions", "learned": "raw-character-to-stack-action controller, including predicted reduction bits"}} {
		if err := writeJSON(filepath.Join(dir, name), v); err != nil {
			t.Fatal(err)
		}
	}
	results := []any{}
	for _, seed := range []int64{1, 2, 3} {
		seedDir := filepath.Join(dir, fmt.Sprintf("seed-%d", seed))
		if err := os.Mkdir(seedDir, 0755); err != nil {
			t.Fatal(err)
		}
		m := NewNeuralStack(seed)
		opt := OptimizerForSize("adam", .001, StackParameters)
		wrapper := &Model{Weights: m.Weights}
		r := rand.New(rand.NewSource(seed * 9181))
		save := func(name string, step int, seconds float64) {
			if err := writeJSON(filepath.Join(seedDir, name), map[string]any{"architecture": "neural-stack-v1", "parameters": StackParameters, "seed": seed, "step": step, "seconds": seconds, "weights": m.Weights, "optimizer": opt}); err != nil {
				t.Fatal(err)
			}
		}
		save("minute-000.json", 0, 0)
		f, err := os.OpenFile(filepath.Join(seedDir, "events.jsonl"), os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0644)
		if err != nil {
			t.Fatal(err)
		}
		enc := json.NewEncoder(f)
		start := time.Now()
		step, minute := 0, 1
		errors, margin := stackLocalScore(m, lessons)
		log := func() {
			if err := enc.Encode(map[string]any{"step": step, "seconds": time.Since(start).Seconds(), "local_errors": errors, "minimum_margin": margin}); err != nil {
				t.Fatal(err)
			}
			t.Logf("seed %d update %d: %d local errors, margin %.4f", seed, step, errors, margin)
		}
		log()
		for step < 20000 && time.Since(start).Seconds() < 180 && (errors != 0 || margin < .05) {
			g := make([]float64, StackParameters)
			for b := 0; b < 64; b++ {
				bucket := byAction[r.Intn(StackActions)]
				lesson := bucket[r.Intn(len(bucket))]
				grad, _ := m.gradient(lesson.X, lesson.Action)
				for i, v := range grad {
					g[i] += v / 64
				}
			}
			_, norm, _ := opt.Apply(wrapper, g)
			if math.IsNaN(norm) || math.IsInf(norm, 0) {
				t.Fatal("nonfinite gradient")
			}
			step++
			if time.Since(start).Seconds() >= float64(minute*60) {
				save(fmt.Sprintf("minute-%03d.json", minute), step, time.Since(start).Seconds())
				minute++
			}
			if step%500 == 0 {
				errors, margin = stackLocalScore(m, lessons)
				save(fmt.Sprintf("step-%06d.json", step), step, time.Since(start).Seconds())
				log()
			}
		}
		errors, margin = stackLocalScore(m, lessons)
		save("selected.json", step, time.Since(start).Seconds())
		log()
		if err = f.Close(); err != nil {
			t.Fatal(err)
		}
		scores := map[string]ExperimentScore{}
		for name, set := range sets {
			s := scoreStack(m, set)
			scores[name] = s
			t.Logf("seed %d %s: %d/%d", seed, name, s.Correct, s.Count)
		}
		tr, err := m.Run("(!(1&(!(1|0)))).", true)
		if err == nil {
			if err = writeJSON(filepath.Join(seedDir, "example-trace.json"), tr); err != nil {
				t.Fatal(err)
			}
		}
		result := map[string]any{"seed": seed, "updates": step, "seconds": time.Since(start).Seconds(), "local_errors": errors, "minimum_margin": margin, "scores": scores}
		if err := writeJSON(filepath.Join(seedDir, "results.json"), result); err != nil {
			t.Fatal(err)
		}
		results = append(results, result)
	}
	if err := writeJSON(filepath.Join(dir, "results.json"), map[string]any{"seeds": results, "parameters": StackParameters, "note": "Teacher-supervised neural stack. Supplied stack and action vocabulary; learned control and bits. Not final-answer-only learning or emergence."}); err != nil {
		t.Fatal(err)
	}
	t.Logf("RESULTS %s", dir)
}
