package main

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"
	"time"
)

type namedLesson struct {
	Token  int
	Top    [4]int
	Bit    int
	Action int
}

func namedLessons(width int) []namedLesson {
	var rows []namedLesson
	for _, top := range reachableRejectContexts() {
		for token := 0; token < 10; token++ {
			rows = append(rows, namedLesson{token, top, -1, rejectTeacher(token, top)})
		}
		for input := 0; input < width; input++ {
			for bit := 0; bit < 2; bit++ {
				rows = append(rows, namedLesson{10 + input, top, bit, rejectTeacher(bit, top)})
			}
		}
	}
	return rows
}

func namedLocalScore(m *NamedStack, rows []stackLesson) (int, float64) {
	errors, margin := 0, 1.0
	for _, e := range rows {
		_, p, a := m.classify(e.X)
		if a != e.Action {
			errors++
		}
		other := 0.0
		for j, v := range p {
			if j != e.Action {
				other = math.Max(other, v)
			}
		}
		margin = math.Min(margin, p[e.Action]-other)
	}
	return errors, margin
}

func namedExhaustiveLocal(m *NamedStack) (int, int, float64) {
	count, errors, margin := 0, 0, 1.0
	contexts := reachableRejectContexts()
	for bits := 0; bits < 1<<m.Width; bits++ {
		reg := registerAssignment(m.Width, bits)
		for _, top := range contexts {
			for token := 0; token < 10+m.Width; token++ {
				labelToken := token
				if token >= 10 {
					labelToken = reg[token-10]
				}
				want := rejectTeacher(labelToken, top)
				_, p, a := m.classify(m.input(token, top, reg))
				count++
				if a != want {
					errors++
				}
				other := 0.0
				for j, v := range p {
					if j != want {
						other = math.Max(other, v)
					}
				}
				margin = math.Min(margin, p[want]-other)
			}
		}
	}
	return count, errors, margin
}

type NamedCase struct {
	Program  string `json:"program"`
	Register string `json:"register"`
	Target   int    `json:"target"`
	Valid    bool   `json:"valid"`
	Group    string `json:"group"`
}
type NamedFailure struct {
	Case     NamedCase `json:"case"`
	Output   int       `json:"output"`
	Rejected bool      `json:"rejected"`
	Error    string    `json:"error,omitempty"`
}
type NamedScore struct {
	Count         int            `json:"count"`
	Correct       int            `json:"correct"`
	RuntimeErrors int            `json:"runtime_errors"`
	Failures      []NamedFailure `json:"failures"`
}

func namedEvaluation() []NamedCase {
	programs := map[string]string{"0.": "literal", "1.": "literal", "((A&B)|((!A)&C)).": "multiplexer", "(((((((A|B)|C)|D)|E)|F)|G)|H).": "all-eight-inputs"}
	for i := 0; i < 8; i++ {
		a := string(byte('A' + i))
		programs[a+"."] = "register-lookup"
		programs["(!"+a+")."] = "negation"
		for j := i + 1; j < 8; j++ {
			b := string(byte('A' + j))
			programs["(("+a+"|"+b+")&(!("+a+"&"+b+")))."] = "xor-fanout"
		}
	}
	r := rand.New(rand.NewSource(98103))
	for i := 0; i < 40; i++ {
		shape := randomLogicShape(r, 3+r.Intn(8))
		var b strings.Builder
		for _, c := range shape {
			if c == '?' {
				b.WriteByte(byte('A' + r.Intn(8)))
			} else {
				b.WriteRune(c)
			}
		}
		programs[b.String()+"."] = "held-out-composition"
	}
	var rows []NamedCase
	// Sort for reproducible manifest and failure ordering.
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
		for bits := 0; bits < 256; bits++ {
			reg := registerAssignment(8, bits)
			y, err := c.Evaluate(reg)
			if err != nil {
				panic(err)
			}
			rows = append(rows, NamedCase{p, RegisterText(reg), y, true, programs[p]})
		}
	}
	for _, p := range []string{"", "AA.", "(A.", "(!).", "((A&B)).", "A..", "x.", "AB", "A>.", "(A B).", "(A&)."} {
		for bits := 0; bits < 256; bits++ {
			rows = append(rows, NamedCase{p, RegisterText(registerAssignment(8, bits)), -1, false, "invalid-syntax"})
		}
	}
	return rows
}

func scoreNamed(m *NamedStack, rows []NamedCase) NamedScore {
	s := NamedScore{Count: len(rows), Failures: []NamedFailure{}}
	for _, e := range rows {
		reg, err := ParseRegister(e.Register, m.Width)
		if err != nil {
			panic(err)
		}
		tr, err := m.Run(e.Program, reg, false)
		ok := err == nil && ((e.Valid && !tr.Rejected && tr.Output == e.Target) || (!e.Valid && tr.Rejected))
		if ok {
			s.Correct++
		} else {
			text := ""
			if err != nil {
				text = err.Error()
				s.RuntimeErrors++
			}
			s.Failures = append(s.Failures, NamedFailure{e, tr.Output, tr.Rejected, text})
		}
	}
	return s
}

func TestRunNamedExperiment(t *testing.T) {
	if os.Getenv("GODELQUARK_NAMED") != "1" {
		t.Skip("explicit local named-input training opt-in")
	}
	dir := filepath.Join("runs/iterations", "neural-stack-named-"+time.Now().UTC().Format("20060102-150405"))
	seedDir := filepath.Join(dir, "seed-1")
	if err := os.Mkdir(dir, 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.Mkdir(seedDir, 0755); err != nil {
		t.Fatal(err)
	}
	save := func(path string, v any) {
		if err := writeJSON(filepath.Join(dir, path), v); err != nil {
			t.Fatal(err)
		}
	}
	parentPath := "runs/iterations/neural-stack-reject-scratch-20260905-223433/seed-1/selected.json"
	raw, err := os.ReadFile(parentPath)
	if err != nil {
		t.Fatal(err)
	}
	parentHash := fmt.Sprintf("%x", sha256.Sum256(raw))
	var parent RejectStack
	if err = json.Unmarshal(raw, &parent); err != nil {
		t.Fatal(err)
	}
	preserved := map[string]string{}
	paths, _ := filepath.Glob("runs/iterations/neural-stack*/seed-*/selected.json")
	for _, p := range paths {
		b, e := os.ReadFile(p)
		if e != nil {
			t.Fatal(e)
		}
		preserved[p] = fmt.Sprintf("%x", sha256.Sum256(b))
	}
	save("preserved.json", preserved)
	rows := namedLessons(8)
	cases := namedEvaluation()
	save("lessons.json", rows)
	save("evaluation.json", cases)
	m, err := NewNamedStack(8, 1, &parent)
	if err != nil {
		t.Fatal(err)
	}
	r := rand.New(rand.NewSource(98101))
	byAction := make([][]namedLesson, 14)
	for _, row := range rows {
		byAction[row.Action] = append(byAction[row.Action], row)
	}
	makeExample := func(row namedLesson, r *rand.Rand) stackLesson {
		reg := registerAssignment(8, r.Intn(256))
		if row.Token >= 10 {
			reg[row.Token-10] = row.Bit
		}
		return stackLesson{m.input(row.Token, row.Top, reg), row.Action}
	}
	devR := rand.New(rand.NewSource(98102))
	dev := make([]stackLesson, 8192)
	for i := range dev {
		dev[i] = makeExample(rows[devR.Intn(len(rows))], devR)
	}
	save("development-local.json", dev)
	save("config.json", map[string]any{"architecture": NamedArchitecture, "register_width": 8, "parameters": m.parameters(), "parent": parentPath, "parent_sha256": parentHash, "supervision": "local action and named-lookup labels", "seed": 1, "sampling_seed": 98101, "optimizer": "fresh Adam .001", "batch": 128, "limit_seconds": 300, "limit_updates": 100000, "selection": "zero exhaustive local errors and margin >= .01; development checks trigger exhaustive check", "raw_names": true, "literal_substitution_at_inference": false})
	opt := OptimizerForSize("adam", .001, m.parameters())
	wrapper := &Model{Weights: m.Weights}
	start := time.Now()
	step, minute := 0, 1
	checkpoint := func(name string) {
		save(filepath.Join("seed-1", name), map[string]any{"architecture": NamedArchitecture, "register_width": 8, "weights": m.Weights, "parameters": m.parameters(), "seed": 1, "step": step, "seconds": time.Since(start).Seconds(), "optimizer": opt, "supervision": "local-action-supervised"})
	}
	checkpoint("minute-000.json")
	f, err := os.OpenFile(filepath.Join(seedDir, "events.jsonl"), os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0644)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	enc := json.NewEncoder(f)
	exhaustiveCount, exhaustiveErrors, exhaustiveMargin := 0, -1, -1.0
	check := func() {
		errors, margin := namedLocalScore(m, dev)
		if err := enc.Encode(map[string]any{"step": step, "seconds": time.Since(start).Seconds(), "development_errors": errors, "minimum_margin": margin}); err != nil {
			t.Fatal(err)
		}
		t.Logf("step %d %.1fs dev errors %d margin %.4f", step, time.Since(start).Seconds(), errors, margin)
		if errors == 0 && margin >= .03 {
			exhaustiveCount, exhaustiveErrors, exhaustiveMargin = namedExhaustiveLocal(m)
			t.Logf("EXHAUSTIVE %d/%d margin %.5f", exhaustiveCount-exhaustiveErrors, exhaustiveCount, exhaustiveMargin)
		}
	}
	check()
	t.Logf("ARTIFACTS %s", dir)
	for step < 100000 && time.Since(start).Seconds() < 300 && (exhaustiveErrors != 0 || exhaustiveMargin < .01) {
		g := make([]float64, m.parameters())
		for b := 0; b < 128; b++ {
			bucket := byAction[r.Intn(14)]
			e := makeExample(bucket[r.Intn(len(bucket))], r)
			grad, _ := m.gradient(e.X, e.Action)
			for i, v := range grad {
				g[i] += v / 128
			}
		}
		_, norm, _ := opt.Apply(wrapper, g)
		if math.IsNaN(norm) || math.IsInf(norm, 0) {
			t.Fatal("nonfinite gradient")
		}
		step++
		if time.Since(start).Seconds() >= float64(minute*60) {
			checkpoint(fmt.Sprintf("minute-%03d.json", minute))
			minute++
		}
		if step%500 == 0 {
			check()
			checkpoint(fmt.Sprintf("step-%06d.json", step))
		}
	}
	checkpoint("selected.json")
	trainingSeconds := time.Since(start).Seconds()
	score := scoreNamed(m, cases)
	result := map[string]any{"parameters": m.parameters(), "register_width": 8, "updates": step, "training_seconds": trainingSeconds, "local_count": exhaustiveCount, "local_errors": exhaustiveErrors, "minimum_margin": exhaustiveMargin, "score": score, "supervision": "local actions and input lookup; not final-answer-only"}
	save("results.json", result)
	save("seed-1/results.json", result)
	for p, before := range preserved {
		b, e := os.ReadFile(p)
		if e != nil || fmt.Sprintf("%x", sha256.Sum256(b)) != before {
			t.Fatal("original changed", p)
		}
	}
	save("preservation-verified.json", preserved)
	t.Logf("RESULT %s %d/%d errors %d", dir, score.Correct, score.Count, score.RuntimeErrors)
}
