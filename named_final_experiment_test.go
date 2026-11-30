package main

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"math"
	"math/bits"
	"math/rand"
	"os"
	"path/filepath"
	"reflect"
	"sort"
	"testing"
	"time"
)

type namedFinalData struct {
	Training    [2][]NamedCase `json:"training"`
	HeldOut     [2][]NamedCase `json:"held_out"`
	Composition []NamedCase    `json:"composition"`
}

func namedFinalDatasets() namedFinalData {
	var d namedFinalData
	programs := map[string]string{}
	for i := 0; i < 8; i++ {
		a, b := byte('A'+i), byte('A'+(i+1)%8)
		programs[fmt.Sprintf("%c.", a)] = "lookup"
		programs[fmt.Sprintf("(!%c).", a)] = "not"
		for _, op := range []byte{'&', '|'} {
			group := "and"
			if op == '|' {
				group = "or"
			}
			programs[fmt.Sprintf("(%c%c%c).", a, op, b)] = group
			programs[fmt.Sprintf("(%c%c%c).", b, op, a)] = group
		}
	}
	keys := make([]string, 0, len(programs))
	for p := range programs {
		keys = append(keys, p)
	}
	sort.Strings(keys)
	for _, p := range keys {
		c, err := ParseNamedCircuit(p, 8)
		if err != nil {
			panic(err)
		}
		for v := 0; v < 256; v++ {
			reg := registerAssignment(8, v)
			y, err := c.Evaluate(reg)
			if err != nil {
				panic(err)
			}
			e := NamedCase{p, RegisterText(reg), y, true, programs[p]}
			first := 1
			if e.Group == "lookup" {
				first = 0
			}
			for stage := first; stage < 2; stage++ {
				if bits.OnesCount8(uint8(v))%2 == 0 {
					d.Training[stage] = append(d.Training[stage], e)
				} else {
					d.HeldOut[stage] = append(d.HeldOut[stage], e)
				}
			}
		}
	}
	compositions := map[string]string{}
	for i := 0; i < 8; i++ {
		a, b, c := byte('A'+i), byte('A'+(i+1)%8), byte('A'+(i+2)%8)
		for _, p := range []string{
			fmt.Sprintf("(!(!%c)).", a), fmt.Sprintf("(!(%c&%c)).", a, b), fmt.Sprintf("(!(%c|%c)).", a, b),
			fmt.Sprintf("((%c&%c)|%c).", a, b, c), fmt.Sprintf("(%c&(%c|%c)).", a, b, c), fmt.Sprintf("((!%c)&%c).", a, b),
		} {
			compositions[p] = "two-gate"
		}
		for j := i + 1; j < 8; j++ {
			b := byte('A' + j)
			compositions[fmt.Sprintf("((%c|%c)&(!(%c&%c))).", a, b, a, b)] = "xor"
		}
	}
	keys = nil
	for p := range compositions {
		keys = append(keys, p)
	}
	sort.Strings(keys)
	for _, p := range keys {
		c, err := ParseNamedCircuit(p, 8)
		if err != nil {
			panic(err)
		}
		for v := 0; v < 256; v++ {
			reg := registerAssignment(8, v)
			y, err := c.Evaluate(reg)
			if err != nil {
				panic(err)
			}
			d.Composition = append(d.Composition, NamedCase{p, RegisterText(reg), y, true, compositions[p]})
		}
	}
	return d
}

// This callback has access to raw inputs and random numbers, never the label.
// Only after the VM stops is its final output compared to the target.
func namedFinalRollout(m *NamedStack, e NamedCase, r *rand.Rand) ([]finalDecision, float64) {
	reg, err := ParseRegister(e.Register, m.Width)
	if err != nil {
		panic(err)
	}
	var ds []finalDecision
	tr, err := runStackMachine(e.Program, false, m.Width, func(token int, top [4]int) ([]int, []float64, []float64, int) {
		x := m.input(token, top, reg)
		h, p, _ := m.classify(x)
		a := finalSample(p, r)
		ds = append(ds, finalDecision{x, h, p, a})
		return x, h, p, a
	})
	if err == nil && !tr.Rejected && tr.Output == e.Target {
		return ds, 1
	}
	return ds, 0
}

func namedFinalGradient(m *NamedStack, d finalDecision, advantage, beta float64, g []float64) {
	entropy := 0.0
	for _, p := range d.P {
		if p > 0 {
			entropy -= p * math.Log(p)
		}
	}
	var dh [StackHidden]float64
	for a, p := range d.P {
		v := advantage * p
		if a == d.Action {
			v -= advantage
		}
		if p > 0 {
			v += beta * p * (math.Log(p) + entropy)
		}
		g[m.outputBias()+a] += v
		for i, h := range d.H {
			g[m.output()+a*StackHidden+i] += v * h
			dh[i] += v * m.Weights[m.output()+a*StackHidden+i]
		}
	}
	for i, h := range d.H {
		v := dh[i] * (1 - h*h)
		g[m.bias()+i] += v
		for _, j := range d.X {
			g[i*m.inputs()+j] += v
		}
	}
}

func namedFinalScores(m *NamedStack, rows []NamedCase) map[string]NamedScore {
	groups := map[string][]NamedCase{"all": rows}
	for _, e := range rows {
		groups[e.Group] = append(groups[e.Group], e)
	}
	out := map[string]NamedScore{}
	for name, group := range groups {
		s := scoreNamed(m, group)
		if len(s.Failures) > 20 {
			s.Failures = s.Failures[:20]
		}
		out[name] = s
	}
	return out
}

func TestNamedFinalProtocol(t *testing.T) {
	d := namedFinalDatasets()
	seen := map[string]bool{}
	if len(d.Training[0]) != 1024 || len(d.Training[1]) != 6144 || len(d.Composition) != 19456 {
		t.Fatal("unexpected dataset dimensions")
	}
	for _, e := range d.Training[1] {
		seen[e.Program+e.Register] = true
	}
	for _, pool := range [][]NamedCase{d.HeldOut[1], d.Composition} {
		for _, e := range pool {
			if seen[e.Program+e.Register] {
				t.Fatal("leakage")
			}
		}
	}
	for _, pool := range [][]NamedCase{d.Training[1], d.HeldOut[1], d.Composition} {
		for _, e := range pool {
			reg, _ := ParseRegister(e.Register, 8)
			y, err := namedIndependent(e.Program, reg)
			if err != nil || y != e.Target {
				t.Fatal("independent oracle mismatch", e)
			}
		}
	}
	m, _ := NewNamedStack(8, 1, nil)
	for seed := int64(0); seed < 100; seed++ {
		e := d.Training[1][int(seed)*31%len(d.Training[1])]
		a, ar := namedFinalRollout(m, e, rand.New(rand.NewSource(seed)))
		e.Target = 1 - e.Target
		b, br := namedFinalRollout(m, e, rand.New(rand.NewSource(seed)))
		if !reflect.DeepEqual(a, b) || ar+br > 1 {
			t.Fatal("answer affected trajectory")
		}
	}
	// Test callback parity with deployed greedy inference, not just the sampler.
	for _, e := range d.Training[1][:128] {
		reg, _ := ParseRegister(e.Register, 8)
		a, ae := m.Run(e.Program, reg, true)
		b, be := runStackMachine(e.Program, true, 8, func(token int, top [4]int) ([]int, []float64, []float64, int) {
			x := m.input(token, top, reg)
			h, p, a := m.classify(x)
			return x, h, p, a
		})
		if !reflect.DeepEqual(a, b) || fmt.Sprint(ae) != fmt.Sprint(be) {
			t.Fatal("VM mismatch")
		}
	}
}

func TestNamedFinalGradient(t *testing.T) {
	m, _ := NewNamedStack(8, 7, nil)
	x := m.input(12, [4]int{1, 2, 0, 5}, registerAssignment(8, 129))
	for _, adv := range []float64{-.7, 0, .8} {
		h, p, _ := m.classify(x)
		g := make([]float64, m.parameters())
		namedFinalGradient(m, finalDecision{x, h, p, 8}, adv, .01, g)
		loss := func() float64 {
			_, p, _ := m.classify(x)
			v := -adv * math.Log(p[8])
			for _, q := range p {
				v += .01 * q * math.Log(q)
			}
			return v
		}
		for i, w := range m.Weights {
			m.Weights[i] = w + 1e-5
			plus := loss()
			m.Weights[i] = w - 1e-5
			minus := loss()
			m.Weights[i] = w
			if math.Abs((plus-minus)/2e-5-g[i]) > 1e-7 {
				t.Fatalf("gradient %d advantage %g", i, adv)
			}
		}
	}
}

type namedFinalStage struct {
	Stage        int        `json:"stage"`
	Steps        int        `json:"steps"`
	SelectedStep int        `json:"selected_step"`
	Seconds      float64    `json:"seconds"`
	Promoted     bool       `json:"promoted"`
	Stop         string     `json:"stop"`
	Training     NamedScore `json:"training"`
}

// Half the groups can revisit failed training examples. Targets remain final
// bits only; no intermediate trace is consulted to form these buckets.
func namedFinalTrainingBucket(ordinary, failed [2][]NamedCase, group int, focused bool) []NamedCase {
	if focused && group < 4 && len(failed[group%2]) > 0 {
		return failed[group%2]
	}
	return ordinary[group%2]
}

func TestNamedFinalFocusedSampling(t *testing.T) {
	ordinary := [2][]NamedCase{{{Program: "A.", Target: 0}}, {{Program: "B.", Target: 1}}}
	failed := [2][]NamedCase{{{Program: "C.", Target: 0}}, {{Program: "D.", Target: 1}}}
	for group := 0; group < 8; group++ {
		if !reflect.DeepEqual(namedFinalTrainingBucket(ordinary, failed, group, false), ordinary[group%2]) {
			t.Fatal("uniform control changed")
		}
		want := ordinary[group%2]
		if group < 4 {
			want = failed[group%2]
		}
		if !reflect.DeepEqual(namedFinalTrainingBucket(ordinary, failed, group, true), want) {
			t.Fatal("incorrect focused mixture")
		}
		if !reflect.DeepEqual(namedFinalTrainingBucket(ordinary, [2][]NamedCase{}, group, true), ordinary[group%2]) {
			t.Fatal("empty failure bucket must fall back to training")
		}
	}
}

func TestRunNamedFinalDiagnostic(t *testing.T) {
	if os.Getenv("GODELQUARK_NAMED_FINAL") != "1" {
		t.Skip("explicit local diagnostic opt-in")
	}
	variant := os.Getenv("GODELQUARK_NAMED_FINAL_VARIANT")
	if variant != "" && variant != "uniform" && variant != "focused" && variant != "uniform-longer" && variant != "focused-longer" {
		t.Fatal("unknown named final variant")
	}
	focused := variant == "focused" || variant == "focused-longer"
	seeds := []int64{1, 2}
	stageLimits := []int{30000, 30000}
	if variant == "uniform-longer" || variant == "focused-longer" {
		seeds = []int64{2}
		stageLimits[0] = 60000
	}
	prefix := "named-final-only-"
	if variant != "" {
		prefix += variant + "-"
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
	save("datasets.json", d)
	if variant != "" {
		save("sampling-comparison.json", map[string]any{"variant": variant, "focused_groups": map[bool]int{true: 4, false: 0}[focused], "failure_refresh_updates": 500, "plan": "experiments/named-final-focused-plan.md", "evaluation_status": "previously inspected validation sets; not a fresh confirmation set"})
	}
	save("config.json", map[string]any{"parameters": 5198, "register_width": 8, "supervision": "final-answer-only", "parent": nil, "seeds": seeds, "sampling_seed_base": 99120, "dataset_sha256": hash(filepath.Join(root, "datasets.json")), "method": "REINFORCE; 8 answer-balanced groups x 8 samples; leave-one-out baseline", "entropy": .01, "temperature": 1, "optimizer": "Adam", "rate": .001, "clip": 1, "stage_limit_seconds": []int{90, 120}, "stage_limit_updates": stageLimits, "selection": "training correct, then fewer runtime errors; first tie wins", "promotion": "two consecutive perfect full-training checks, 500 updates apart", "plan": "experiments/named-final-only-plan.md"})
	sources := map[string]string{}
	for _, p := range []string{"named_final_experiment_test.go", "named_stack.go", "rejection.go", "optimizer.go", "experiments/named-final-only-plan.md"} {
		sources[p] = hash(p)
	}
	if variant != "" {
		sources["experiments/named-final-focused-plan.md"] = hash("experiments/named-final-focused-plan.md")
	}
	save("source-hashes.json", sources)
	preserved := map[string]string{}
	paths, err := filepath.Glob("runs/iterations/neural-stack*/seed-*/selected.json")
	if err != nil {
		t.Fatal(err)
	}
	priorDiagnostics, err := filepath.Glob("runs/iterations/named-final-only*/seed-*/selected.json")
	if err != nil {
		t.Fatal(err)
	}
	paths = append(paths, priorDiagnostics...)
	for _, p := range paths {
		preserved[p] = hash(p)
	}
	save("preserved.json", preserved)
	t.Logf("ARTIFACTS %s", root)
	allStages := map[string][]namedFinalStage{}
	for _, seed := range seeds {
		dir := fmt.Sprintf("seed-%d", seed)
		if err := os.Mkdir(filepath.Join(root, dir), 0755); err != nil {
			t.Fatal(err)
		}
		m, err := NewNamedStack(8, seed, nil)
		if err != nil {
			t.Fatal(err)
		}
		r := rand.New(rand.NewSource(99120 + seed))
		opt := OptimizerForSize("adam", .001, m.parameters())
		start := time.Now()
		minute := 1
		globalStep := 0
		checkpoint := func(name string, step int) {
			save(filepath.Join(dir, name), map[string]any{"architecture": m.Architecture, "register_width": m.Width, "weights": m.Weights, "supervision": "final-answer-only", "seed": seed, "step": step, "seconds": time.Since(start).Seconds(), "optimizer": opt})
		}
		checkpoint("minute-000.json", 0)
		f, err := os.OpenFile(filepath.Join(root, dir, "events.jsonl"), os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0644)
		if err != nil {
			t.Fatal(err)
		}
		enc := json.NewEncoder(f)
		for stage := 0; stage < 2; stage++ {
			pool := d.Training[stage]
			var buckets [2][]NamedCase
			var failed [2][]NamedCase
			for _, e := range pool {
				buckets[e.Target] = append(buckets[e.Target], e)
			}
			stageStart := time.Now()
			capSeconds := []float64{90, 120}[stage]
			streak := 0
			steps := 0
			bestStep := 0
			best := NamedScore{Correct: -1}
			var bestWeights []float64
			var bestOpt Optimizer
			rewards := 0.0
			episodes := 0
			check := func() {
				score := scoreNamed(m, pool)
				failed = [2][]NamedCase{}
				for _, f := range score.Failures {
					failed[f.Case.Target] = append(failed[f.Case.Target], f.Case)
				}
				if score.Correct > best.Correct || (score.Correct == best.Correct && score.RuntimeErrors < best.RuntimeErrors) {
					best = score
					bestWeights = copyValues(m.Weights)
					bestOpt = opt.Clone()
					bestStep = steps
				}
				if score.Correct == score.Count {
					streak++
				} else {
					streak = 0
				}
				if err := enc.Encode(map[string]any{"stage": stage, "step": globalStep, "stage_step": steps, "seconds": time.Since(start).Seconds(), "correct": score.Correct, "count": score.Count, "runtime_errors": score.RuntimeErrors, "rewards": rewards, "episodes": episodes, "failed_by_target": []int{len(failed[0]), len(failed[1])}, "focused": focused}); err != nil {
					t.Fatal(err)
				}
				t.Logf("seed %d stage %d step %d train %d/%d errors %d %.1fs", seed, stage, steps, score.Correct, score.Count, score.RuntimeErrors, time.Since(stageStart).Seconds())
				rewards = 0
				episodes = 0
			}
			check()
			for steps < stageLimits[stage] && time.Since(stageStart).Seconds() < capSeconds && streak < 2 {
				g := make([]float64, m.parameters())
				for group := 0; group < 8; group++ {
					bucket := namedFinalTrainingBucket(buckets, failed, group, focused)
					e := bucket[r.Intn(len(bucket))]
					var traces [8][]finalDecision
					var scores [8]float64
					total := 0.0
					for k := 0; k < 8; k++ {
						traces[k], scores[k] = namedFinalRollout(m, e, r)
						total += scores[k]
					}
					rewards += total
					episodes += 8
					for k, trace := range traces {
						adv := scores[k] - (total-scores[k])/7
						for _, decision := range trace {
							namedFinalGradient(m, decision, adv/64, .01/(64*float64(len(trace))), g)
						}
					}
				}
				_, norm, _ := opt.Apply(&Model{Weights: m.Weights}, g)
				if math.IsNaN(norm) || math.IsInf(norm, 0) {
					t.Fatal("nonfinite gradient")
				}
				steps++
				globalStep++
				if time.Since(start).Seconds() >= float64(minute*60) {
					checkpoint(fmt.Sprintf("minute-%03d.json", minute), globalStep)
					minute++
				}
				if globalStep%5000 == 0 {
					checkpoint(fmt.Sprintf("step-%06d.json", globalStep), globalStep)
				}
				if steps%500 == 0 {
					check()
				}
			}
			promoted := streak >= 2
			if steps%500 != 0 {
				check()
			} // final partial check cannot trigger promotion
			reason := "time-limit"
			if steps >= stageLimits[stage] {
				reason = "update-limit"
			}
			if promoted {
				reason = "perfect-training-twice"
			}
			checkpoint(fmt.Sprintf("stage-%d-last.json", stage), globalStep)
			seconds := time.Since(stageStart).Seconds()
			m.Weights = bestWeights
			opt = bestOpt
			checkpoint(fmt.Sprintf("stage-%d-selected.json", stage), globalStep-steps+bestStep)
			if len(best.Failures) > 20 {
				best.Failures = best.Failures[:20]
			}
			allStages[dir] = append(allStages[dir], namedFinalStage{stage, steps, bestStep, seconds, promoted, reason, best})
			if !promoted {
				break
			}
		}
		checkpoint("selected.json", opt.T)
		if err := f.Close(); err != nil {
			t.Fatal(err)
		}
	}
	save("training-results.json", allStages)
	// Evaluation is deliberately after all training runs in this arm have stopped.
	results := map[string]any{}
	for _, seed := range seeds {
		dir := fmt.Sprintf("seed-%d", seed)
		m, err := ReadNamedStack(filepath.Join(root, dir, "selected.json"))
		if err != nil {
			t.Fatal(err)
		}
		results[dir] = map[string]any{"training": namedFinalScores(m, d.Training[1]), "held_out": namedFinalScores(m, d.HeldOut[1]), "composition": namedFinalScores(m, d.Composition), "selected_sha256": hash(filepath.Join(root, dir, "selected.json"))}
		for i, p := range []string{"A.", "H.", "(!A).", "(A&B).", "(A|B).", "((A|B)&(!(A&B)))."} {
			reg := registerAssignment(8, 128)
			tr, err := m.Run(p, reg, true)
			save(filepath.Join(dir, fmt.Sprintf("trace-%02d.json", i)), map[string]any{"register": reg, "trace": tr, "error": fmt.Sprint(err)})
		}
	}
	controlPath := "runs/iterations/neural-stack-named-20260905-235322/seed-1/selected.json"
	control, err := ReadNamedStack(controlPath)
	if err != nil {
		t.Fatal(err)
	}
	results["supervised-control"] = map[string]any{"path": controlPath, "training": namedFinalScores(control, d.Training[1]), "held_out": namedFinalScores(control, d.HeldOut[1]), "composition": namedFinalScores(control, d.Composition)}
	save("results.json", results)
	for p, want := range preserved {
		if hash(p) != want {
			t.Fatal("preserved weights changed", p)
		}
	}
	save("preservation-verified.json", preserved)
	t.Logf("COMPLETE %s", root)
}
