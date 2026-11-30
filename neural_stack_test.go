package main

import (
	"encoding/json"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

func TestStackServerIsolation(t *testing.T) {
	dir := t.TempDir()
	trial := "neural-stack-fixture"
	seedDir := filepath.Join(dir, "iterations", trial, "seed-1")
	if err := os.MkdirAll(seedDir, 0755); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(seedDir, "selected.json")
	if err := writeJSON(path, map[string]any{"architecture": "neural-stack-v1", "weights": NewNeuralStack(1).Weights}); err != nil {
		t.Fatal(err)
	}
	before, _ := os.ReadFile(path)
	m := &Manager{dir: dir}
	h := handler(m)
	for _, tc := range []struct {
		path, body string
		status     int
	}{
		{"/api/stack-state", "{}", 200},
		{"/api/stack", `{"trial":"neural-stack-fixture","seed":1,"snapshot":"selected.json","program":"1."}`, 200},
		{"/api/stack", `{"trial":"../neural-stack-fixture","seed":1,"snapshot":"selected.json","program":"1."}`, 400},
		{"/api/stack", `{"trial":"neural-stack-fixture","seed":1,"snapshot":"../selected.json","program":"1."}`, 400},
	} {
		req := httptest.NewRequest(http.MethodPost, "http://localhost"+tc.path, strings.NewReader(tc.body))
		req.Header.Set("Content-Type", "application/json")
		w := httptest.NewRecorder()
		h.ServeHTTP(w, req)
		if w.Code != tc.status {
			t.Fatalf("%s: %d %s", tc.path, w.Code, w.Body.String())
		}
		if tc.status == 200 {
			var data any
			if err := json.Unmarshal(w.Body.Bytes(), &data); err != nil {
				t.Fatal(err)
			}
		}
	}
	after, _ := os.ReadFile(path)
	if string(before) != string(after) || m.trial != nil {
		t.Fatal("inspection mutated checkpoint or started training")
	}
	if _, err := ReadNeuralStack(path); err != nil {
		t.Fatal(err)
	}
}

func TestNeuralStackGradient(t *testing.T) {
	m := NewNeuralStack(1)
	x := stackInput(6, [4]int{1, 2, 0, 5})
	g, _ := m.gradient(x, 8)
	for i := range m.Weights {
		old := m.Weights[i]
		eps := 1e-5
		m.Weights[i] = old + eps
		_, p, _ := m.classify(x)
		a := -math.Log(p[8])
		m.Weights[i] = old - eps
		_, p, _ = m.classify(x)
		b := -math.Log(p[8])
		m.Weights[i] = old
		if math.Abs((a-b)/(2*eps)-g[i]) > 1e-7 {
			t.Fatalf("gradient mismatch %d", i)
		}
	}
	if StackParameters > 65536 {
		t.Fatal("parameter ceiling")
	}
}

func TestNeuralStackIsReadOnly(t *testing.T) {
	m := NewNeuralStack(8)
	before := copyValues(m.Weights)
	_, _ = m.Run("(!(1|0)).", true)
	if !reflect.DeepEqual(before, m.Weights) {
		t.Fatal("inference changed weights")
	}
}

func TestZeroStackWeightsCannotEvaluate(t *testing.T) {
	m := &NeuralStack{Weights: make([]float64, StackParameters)}
	for _, program := range []string{"0.", "1.", "(1&1).", "(!(0|1))."} {
		tr, err := m.Run(program, false)
		if err == nil || tr.Output != -1 {
			t.Fatal("zero weights unexpectedly evaluated Boolean input")
		}
	}
}
