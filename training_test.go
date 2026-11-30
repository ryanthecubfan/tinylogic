package main

import (
	"encoding/json"
	"math"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"
)

func TestFastBackwardAndPreview(t *testing.T) {
	m := NewModel(3)
	p, _ := m.Forward("((1|0)&(!1))>0>.")
	y, _ := Evaluate("((1|0)&(!1))>0>.")
	full := m.Backward(p, y).Gradient
	fast := m.backward(p, y, false).Gradient
	for i := range full {
		if math.Abs(full[i]-fast[i]) > 1e-12 {
			t.Fatalf("fast gradient %d differs", i)
		}
	}
	o := NewOptimizer("adam", .001)
	before := copyValues(m.Weights)
	tr, err := Preview(m, o, "(1&0)>.", 3, 0, "test")
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(before, m.Weights) || o.T != 0 {
		t.Fatal("preview mutated training state")
	}
	for i, g := range tr.Backward.Gradient {
		scaled := g * tr.ClipScale
		expected := -.001 * scaled / (math.Abs(scaled) + 1e-8)
		if math.Abs(expected-tr.Delta[i]) > 1e-12 {
			t.Fatalf("Adam first step %d", i)
		}
	}
}

func TestOptimizerResume(t *testing.T) {
	m := NewModel(4)
	o := NewOptimizer("adam", .001)
	update := func(m *Model, o *Optimizer, step int) {
		e := Sample(4, step, "nested")
		p, _ := m.Forward(e.Program)
		o.Apply(m, m.backward(p, e.Targets, false).Gradient)
	}
	for i := 0; i < 10; i++ {
		update(m, &o, i)
	}
	bytes, _ := json.Marshal(Checkpoint{Weights: m.Weights, Optimizer: o, Step: 10})
	var c Checkpoint
	if err := json.Unmarshal(bytes, &c); err != nil {
		t.Fatal(err)
	}
	resumed := &Model{Weights: c.Weights}
	for i := 10; i < 20; i++ {
		update(m, &o, i)
		update(resumed, &c.Optimizer, i)
	}
	if !reflect.DeepEqual(m.Weights, resumed.Weights) || !reflect.DeepEqual(o, c.Optimizer) {
		t.Fatal("resume diverged")
	}
}

func TestFrozenCurriculum(t *testing.T) {
	e := FrozenEvaluation()
	again := FrozenEvaluation()
	if !reflect.DeepEqual(e, again) {
		t.Fatal("protocol unstable")
	}
	known := map[string]bool{}
	for _, shape := range trainShapes {
		known[shape] = true
	}
	for _, shape := range append(append([]string{}, novelShapes...), deepShapes...) {
		if known[shape] {
			t.Fatal("structural leakage", shape)
		}
	}
	for _, example := range e.Examples {
		got, err := Evaluate(example.Program)
		if err != nil || !reflect.DeepEqual(got, example.Targets) {
			t.Fatal("incorrect frozen target", example)
		}
	}
	for i := 0; i < 1000; i++ {
		sample := Sample(1, i*10, "curriculum")
		if sample.Program != Sample(1, i*10, "curriculum").Program {
			t.Fatal("sampling not reproducible")
		}
		for _, expr := range strings.Split(strings.TrimSuffix(sample.Program, "."), ">") {
			if expr == "" {
				continue
			}
			shape := strings.NewReplacer("0", "?", "1", "?").Replace(expr)
			if !known[shape] {
				t.Fatal("training contains withheld shape", shape)
			}
		}
	}
	t.Logf("Frozen protocol %s; %d cases; SHA256 %s", e.Protocol, len(e.Examples), e.Hash)
}

func TestTrialPersistenceAndControls(t *testing.T) {
	dir := t.TempDir()
	m, err := NewManager(dir)
	if err != nil {
		t.Fatal(err)
	}
	c := Config{Seed: 1, Rate: .001, Optimizer: "adam", Mode: "gates", MaxSeconds: 1, MaxSteps: 10}
	if err = m.Start(c); err != nil {
		t.Fatal(err)
	}
	deadline := time.Now().Add(5 * time.Second)
	for {
		m.mu.Lock()
		status := m.trial.Status
		m.mu.Unlock()
		if status == "completed" {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("training did not stop")
		}
		time.Sleep(time.Millisecond)
	}
	m.mu.Lock()
	tr := *m.trial
	m.mu.Unlock()
	if tr.Step != 10 || len(tr.Snapshots) != 2 || tr.Snapshots[0].Minute != 0 {
		t.Fatal("missing initialization or final checkpoint")
	}
	log, err := os.ReadFile(filepath.Join(dir, tr.ID, "events.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	for _, line := range strings.Split(strings.TrimSpace(string(log)), "\n") {
		if !json.Valid([]byte(line)) {
			t.Fatal("invalid log")
		}
	}
	for _, event := range []string{"start", "checkpoint", "development", "completed"} {
		if !strings.Contains(string(log), `"event":"`+event+`"`) {
			t.Fatal("missing event", event)
		}
	}
	if err = m.Load(tr.ID, tr.Snapshots[0].File); err == nil {
		t.Fatal("allowed rewind of trial")
	}
	if err = m.Load(tr.ID, tr.Snapshots[1].File); err != nil {
		t.Fatal(err)
	}
	if err = m.Resume(); err == nil {
		t.Fatal("allowed resume beyond configured limit")
	}
	if _, err = m.readCheckpoint("../escape", "file.json"); err == nil {
		t.Fatal("allowed path traversal")
	}
	if _, err = m.Evaluate(); err != nil {
		t.Fatal(err)
	}
	if err = m.Stop(); err != nil {
		t.Fatal(err)
	}
	m.log.Close()
	restarted, err := NewManager(dir)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(restarted.spentBefore-tr.Seconds) > 1e-8 {
		t.Fatal("lost training budget")
	}
}

func TestHTTPContract(t *testing.T) {
	m, err := NewManager(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	h := handler(m)
	for _, tc := range []struct {
		method, path, origin, body string
		code                       int
	}{{"GET", "/api/state", "", "", 200}, {"GET", "/api/start", "", "", 405}, {"POST", "/api/start", "http://evil.test", "{}", 403}, {"POST", "/api/trace", "", `{"program":"1>."}`, 200}, {"POST", "/api/trace", "", `{"program":"(1&)>."}`, 400}, {"GET", "/", "", "", 200}} {
		r := httptest.NewRequest(tc.method, "http://127.0.0.1:7351"+tc.path, strings.NewReader(tc.body))
		r.Header.Set("Content-Type", "application/json")
		if tc.origin != "" {
			r.Header.Set("Origin", tc.origin)
		}
		w := httptest.NewRecorder()
		h.ServeHTTP(w, r)
		if w.Code != tc.code {
			t.Fatalf("%s %s: got %d want %d: %s", tc.method, tc.path, w.Code, tc.code, w.Body.String())
		}
	}
}
