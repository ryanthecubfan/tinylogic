package main

import (
	"crypto/sha256"
	"encoding/hex"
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

func reachableRejectContexts() [][4]int {
	seen := map[[4]int]bool{}
	frames := [][]int{{5}, {5, 4}, {5, 0, 2}, {5, 1, 2}, {5, 0, 3}, {5, 1, 3}}
	add := func(stack []int) {
		top := [4]int{7, 7, 7, 7}
		for i := range top {
			if len(stack) > i {
				top[i] = stack[len(stack)-1-i]
			}
		}
		seen[top] = true
	}
	var visit func([]int, int)
	visit = func(stack []int, depth int) {
		add(stack)
		for b := 0; b < 2; b++ {
			s := append(append([]int{}, stack...), b)
			add(s)
		}
		if depth == 4 {
			return
		}
		for _, f := range frames {
			visit(append(append([]int{}, stack...), f...), depth+1)
		}
	}
	visit(nil, 0)
	add([]int{0, 6})
	add([]int{1, 6})
	contexts := make([][4]int, 0, len(seen))
	for c := range seen {
		contexts = append(contexts, c)
	}
	sort.Slice(contexts, func(i, j int) bool {
		for k := 0; k < 4; k++ {
			if contexts[i][k] != contexts[j][k] {
				return contexts[i][k] < contexts[j][k]
			}
		}
		return false
	})
	return contexts
}

// Training teacher only. All malformed-prefix decisions remain outside inference.
func rejectTeacher(token int, top [4]int) int {
	expectsExpression := top[0] == 7 || top[0] == 5 || top[0] == 4 || top[0] == 2 || top[0] == 3
	if (token == 0 || token == 1 || token == 5) && expectsExpression {
		return token
	}
	if token == 4 && top[0] == 5 {
		return 4
	}
	if (token == 2 || token == 3) && top[0] < 2 && top[1] == 5 {
		return token
	}
	if token == 6 && top[0] < 2 {
		if top[1] == 4 && top[2] == 5 {
			y, _ := EvaluateSingle(fmt.Sprintf("(!%d).", top[0]))
			return 6 + y[0]
		}
		if (top[1] == 2 || top[1] == 3) && top[2] < 2 && top[3] == 5 {
			y, _ := EvaluateSingle(fmt.Sprintf("(%d%c%d).", top[2], StackSymbols[top[1]], top[0]))
			return 8 + y[0]
		}
	}
	if token == 7 && top[0] < 2 && top[1] == 7 {
		return 13
	}
	if token == 9 && top[0] == 6 && top[1] < 2 && top[2] == 7 {
		return 10 + top[1]
	}
	return 12
}

func rejectionLessons() []stackLesson {
	var rows []stackLesson
	for _, top := range reachableRejectContexts() {
		for token := 0; token < 10; token++ {
			rows = append(rows, stackLesson{rejectInput(token, top), rejectTeacher(token, top)})
		}
	}
	return rows
}

type RejectionCase struct {
	Program string `json:"program"`
	Valid   bool   `json:"valid"`
	Target  int    `json:"target"`
	Group   string `json:"group"`
}
type RejectionScore struct {
	Count         int   `json:"count"`
	Correct       int   `json:"correct"`
	Valid         int   `json:"valid"`
	ValidCorrect  int   `json:"valid_correct"`
	Invalid       int   `json:"invalid"`
	Rejected      int   `json:"rejected"`
	RuntimeErrors int   `json:"runtime_errors"`
	Failures      []any `json:"failures"`
}

func rejectionCases(t *testing.T) []RejectionCase {
	seen := map[string]bool{}
	cases := []RejectionCase{}
	add := func(program, group string) {
		if seen[program] {
			return
		}
		seen[program] = true
		y, err := EvaluateSingle(program)
		target := -1
		if err == nil {
			target = y[0]
		}
		cases = append(cases, RejectionCase{program, err == nil, target, group})
	}
	for _, e := range MoEEvaluation().Examples {
		add(e.Program, "original")
	}
	raw, err := os.ReadFile("runs/iterations/neural-stack-20260905-215317/final-evaluation.json")
	if err != nil {
		t.Fatal(err)
	}
	var fresh EvaluationSet
	if err = json.Unmarshal(raw, &fresh); err != nil {
		t.Fatal(err)
	}
	for _, e := range fresh.Examples {
		add(e.Program, "prior_fresh")
	}
	for _, e := range logicStressSet().Examples {
		add(e.Program, "depth_stress")
	}
	for _, p := range exhaustiveLogicPrograms(4) {
		add(p+".", "exhaustive_valid")
	}
	for _, b := range []string{"0", "1"} {
		p := b
		for i := 0; i < 1364; i++ {
			p = "(!" + p + ")"
		}
		add(p+".", "boundary_valid")
		add(p, "boundary_missing_end")
		add(p[:len(p)-1]+".", "boundary_missing_close")
		for _, op := range []string{"&", "|"} {
			p = b
			for i := 0; i < 1023; i++ {
				p = "(" + p + op + b + ")"
			}
			add(p+".", "boundary_valid")
		}
	}
	var enumerate func(string, int)
	enumerate = func(p string, left int) {
		add(p, "exhaustive_short_strings")
		if left == 0 {
			return
		}
		for _, c := range MoEAlphabet {
			enumerate(p+string(c), left-1)
		}
	}
	enumerate("", 5)
	r := rand.New(rand.NewSource(91055))
	unknown := []string{"x", " ", "\n", "\t", "\x00", "π", "🙂"}
	for i := 0; i < 500; i++ {
		shape := randomLogicShape(r, r.Intn(13))
		p := instantiate(shape, r.Int()) + "."
		add(p, "seeded_valid")
		for j := 0; j < 8; j++ {
			at := r.Intn(len(p))
			add(p[:at]+p[at+1:], "deletion")
			add(p[:at]+string(MoEAlphabet[r.Intn(8)])+p[at+1:], "substitution")
			add(p[:at]+string(MoEAlphabet[r.Intn(8)])+p[at:], "insertion")
			add(p[:at], "truncation")
			bad := unknown[r.Intn(len(unknown))]
			add(p[:at]+bad+p[at:], "unknown_character")
			add(p+bad, "trailing_garbage")
		}
		add(p+".", "extra_period")
		add(p+"1.", "extra_expression")
	}
	return cases
}

func rejectionLocalScore(m *RejectStack, rows []stackLesson) (int, float64) {
	errors := 0
	margin := 1.0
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

func scoreRejection(m *RejectStack, cases []RejectionCase) RejectionScore {
	s := RejectionScore{Count: len(cases), Failures: []any{}}
	for _, e := range cases {
		tr, err := m.Run(e.Program, false)
		ok := false
		if e.Valid {
			s.Valid++
			ok = err == nil && !tr.Rejected && tr.Output == e.Target
			if ok {
				s.ValidCorrect++
			}
		} else {
			s.Invalid++
			ok = err == nil && tr.Rejected
			if ok {
				s.Rejected++
			}
		}
		if err != nil {
			s.RuntimeErrors++
		}
		if ok {
			s.Correct++
		} else {
			errorText := ""
			if err != nil {
				errorText = err.Error()
			}
			s.Failures = append(s.Failures, map[string]any{"case": e, "output": tr.Output, "rejected": tr.Rejected, "error": errorText})
		}
	}
	return s
}

func TestRunRejectionExperiment(t *testing.T) {
	if os.Getenv("GODELQUARK_REJECTION") != "1" {
		t.Skip("explicit local rejection training opt-in")
	}
	stamp := time.Now().UTC().Format("20060102-150405")
	root := "runs/iterations"
	manifestDir := filepath.Join(root, "rejection-protocol-"+stamp)
	if err := os.Mkdir(manifestDir, 0755); err != nil {
		t.Fatal(err)
	}
	cases := rejectionCases(t)
	lessons := rejectionLessons()
	if err := writeJSON(filepath.Join(manifestDir, "evaluation.json"), cases); err != nil {
		t.Fatal(err)
	}
	if err := writeJSON(filepath.Join(manifestDir, "lessons.json"), lessons); err != nil {
		t.Fatal(err)
	}
	manifestBytes, err := os.ReadFile(filepath.Join(manifestDir, "evaluation.json"))
	if err != nil {
		t.Fatal(err)
	}
	manifestHash := sha256.Sum256(manifestBytes)
	parentPath := "runs/iterations/neural-stack-20260905-215317/seed-1/selected.json"
	parentBytes, err := os.ReadFile(parentPath)
	if err != nil {
		t.Fatal(err)
	}
	parentHash := sha256.Sum256(parentBytes)
	parent, err := ReadNeuralStack(parentPath)
	if err != nil {
		t.Fatal(err)
	}
	byAction := make([][]stackLesson, RejectActions)
	for _, e := range lessons {
		byAction[e.Action] = append(byAction[e.Action], e)
	}
	for a, b := range byAction {
		if len(b) == 0 {
			t.Fatalf("missing action %d", a)
		}
	}
	t.Logf("Frozen %d evaluation strings and %d local lessons", len(cases), len(lessons))
	for _, mode := range []string{"finetune", "scratch"} {
		dir := filepath.Join(root, "neural-stack-reject-"+mode+"-"+stamp)
		seedDir := filepath.Join(dir, "seed-1")
		if err := os.MkdirAll(seedDir, 0755); err != nil {
			t.Fatal(err)
		}
		var source *NeuralStack
		if mode == "finetune" {
			source = parent
		}
		m := NewRejectStack(1, source)
		opt := OptimizerForSize("adam", .001, RejectParameters)
		wrapper := &Model{Weights: m.Weights}
		r := rand.New(rand.NewSource(19181))
		if err := writeJSON(filepath.Join(dir, "config.json"), map[string]any{"architecture": "neural-stack-reject-v1", "mode": mode, "parameters": RejectParameters, "parent_checkpoint_sha256": hex.EncodeToString(parentHash[:]), "protocol": manifestDir, "evaluation_sha256": hex.EncodeToString(manifestHash[:]), "seed": 1, "optimizer": "fresh Adam .001", "batch": 64, "limit_seconds": 180, "limit_updates": 20000}); err != nil {
			t.Fatal(err)
		}
		save := func(name string, step int, seconds float64) {
			if err := writeJSON(filepath.Join(seedDir, name), map[string]any{"architecture": "neural-stack-reject-v1", "weights": m.Weights, "parameters": RejectParameters, "step": step, "seconds": seconds, "seed": 1, "optimizer": opt}); err != nil {
				t.Fatal(err)
			}
		}
		save("minute-000.json", 0, 0)
		f, err := os.OpenFile(filepath.Join(seedDir, "events.jsonl"), os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0644)
		if err != nil {
			t.Fatal(err)
		}
		enc := json.NewEncoder(f)
		start := time.Now()
		step, minute := 0, 1
		errors, margin := rejectionLocalScore(m, lessons)
		log := func() {
			if err := enc.Encode(map[string]any{"step": step, "seconds": time.Since(start).Seconds(), "local_errors": errors, "minimum_margin": margin}); err != nil {
				t.Fatal(err)
			}
			t.Logf("%s step %d: %d local errors; margin %.5f", mode, step, errors, margin)
		}
		log()
		for step < 20000 && time.Since(start).Seconds() < 180 && (errors > 0 || margin < .05) {
			g := make([]float64, RejectParameters)
			for b := 0; b < 64; b++ {
				bucket := byAction[r.Intn(RejectActions)]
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
				errors, margin = rejectionLocalScore(m, lessons)
				save(fmt.Sprintf("step-%06d.json", step), step, time.Since(start).Seconds())
				log()
			}
		}
		errors, margin = rejectionLocalScore(m, lessons)
		save("selected.json", step, time.Since(start).Seconds())
		log()
		if err = f.Close(); err != nil {
			t.Fatal(err)
		}
		score := scoreRejection(m, cases)
		result := map[string]any{"mode": mode, "seed": 1, "updates": step, "seconds": time.Since(start).Seconds(), "local_errors": errors, "minimum_margin": margin, "evaluation_sha256": hex.EncodeToString(manifestHash[:]), "score": score}
		if err := writeJSON(filepath.Join(seedDir, "results.json"), result); err != nil {
			t.Fatal(err)
		}
		if err := writeJSON(filepath.Join(dir, "results.json"), result); err != nil {
			t.Fatal(err)
		}
		t.Logf("RESULT %s valid %d/%d invalid rejected %d/%d runtime errors %d", dir, score.ValidCorrect, score.Valid, score.Rejected, score.Invalid, score.RuntimeErrors)
	}
	after, err := os.ReadFile(parentPath)
	if err != nil || sha256.Sum256(after) != parentHash {
		t.Fatal("original checkpoint changed")
	}
}

func TestRejectionGradientsAndTransfer(t *testing.T) {
	parent := NewNeuralStack(1)
	before := copyValues(parent.Weights)
	m := NewRejectStack(2, parent)
	if len(m.Weights) != 3662 {
		t.Fatal("wrong size")
	}
	for h := 0; h < 64; h++ {
		if m.Weights[RejectBias+h] != parent.Weights[StackBias+h] {
			t.Fatal("bias not copied")
		}
		for j := 0; j < 36; j++ {
			mapped := j
			if j >= 8 {
				slot, s := (j-8)/7, (j-8)%7
				if s == 6 {
					s = 7
				}
				mapped = 10 + slot*8 + s
			}
			if m.Weights[h*42+mapped] != parent.Weights[h*36+j] {
				t.Fatal("input weight not copied")
			}
		}
	}
	x := rejectInput(9, [4]int{6, 1, 7, 7})
	g, _ := m.gradient(x, 11)
	for i := range m.Weights {
		old := m.Weights[i]
		eps := 1e-5
		m.Weights[i] = old + eps
		_, p, _ := m.classify(x)
		a := -math.Log(p[11])
		m.Weights[i] = old - eps
		_, p, _ = m.classify(x)
		b := -math.Log(p[11])
		m.Weights[i] = old
		if math.Abs((a-b)/(2*eps)-g[i]) > 1e-7 {
			t.Fatalf("gradient mismatch %d", i)
		}
	}
	for i, w := range parent.Weights {
		if before[i] != w {
			t.Fatal("parent mutated")
		}
	}
}

func TestRejectTeacherCoverage(t *testing.T) {
	contexts := reachableRejectContexts()
	seen := map[[4]int]bool{}
	for _, c := range contexts {
		seen[c] = true
	}
	for _, e := range append(MoEEvaluation().Examples, logicStressSet().Examples...) {
		stack := []int{}
		for at := 0; at <= len(e.Program); at++ {
			top := [4]int{7, 7, 7, 7}
			for i := range top {
				if len(stack) > i {
					top[i] = stack[len(stack)-1-i]
				}
			}
			if !seen[top] {
				t.Fatalf("uncovered context %v", top)
			}
			token := 9
			if at < len(e.Program) {
				token = strings.IndexByte(MoEAlphabet, e.Program[at])
			}
			a := rejectTeacher(token, top)
			switch {
			case a < 6:
				stack = append(stack, a)
			case a < 10:
				n := 3
				if a >= 8 {
					n = 4
				}
				stack = append(stack[:len(stack)-n], a%2)
			case a < 12:
				if at != len(e.Program) || a-10 != e.Targets[0] {
					t.Fatal("teacher wrong answer")
				}
			case a == 12:
				t.Fatal("teacher rejects valid expression")
			case a == 13:
				stack = append(stack, 6)
			}
		}
	}
}
