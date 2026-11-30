package main

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"sync"
	"time"
)

type Config struct {
	Architecture string  `json:"architecture,omitempty"`
	Seed         int64   `json:"seed"`
	Rate         float64 `json:"rate"`
	Optimizer    string  `json:"optimizer"`
	Mode         string  `json:"mode"`
	MaxSeconds   float64 `json:"max_seconds"`
	MaxSteps     int     `json:"max_steps"`
}

type Point struct {
	Step     int     `json:"step"`
	Seconds  float64 `json:"seconds"`
	Loss     float64 `json:"loss"`
	Accuracy float64 `json:"development_accuracy"`
}
type Snapshot struct {
	File    string  `json:"file"`
	Label   string  `json:"label"`
	Step    int     `json:"step"`
	Seconds float64 `json:"seconds"`
	Minute  int     `json:"minute"`
}
type Trial struct {
	ID             string     `json:"id"`
	Host           string     `json:"host"`
	Started        string     `json:"started"`
	Status         string     `json:"status"`
	Error          string     `json:"error,omitempty"`
	Config         Config     `json:"config"`
	Step           int        `json:"step"`
	Seconds        float64    `json:"seconds"`
	LastProgram    string     `json:"last_program"`
	Loss           float64    `json:"loss"`
	Protocol       string     `json:"protocol"`
	EvaluationHash string     `json:"evaluation_hash"`
	History        []Point    `json:"history"`
	Snapshots      []Snapshot `json:"snapshots"`
	Scores         []Score    `json:"scores,omitempty"`
	EvaluatedStep  int        `json:"evaluated_step"`
}
type Checkpoint struct {
	Schema         string    `json:"schema"`
	TrialID        string    `json:"trial_id"`
	Config         Config    `json:"config"`
	Step           int       `json:"step"`
	Seconds        float64   `json:"seconds"`
	Protocol       string    `json:"protocol"`
	EvaluationHash string    `json:"evaluation_hash"`
	Weights        []float64 `json:"weights"`
	Optimizer      Optimizer `json:"optimizer"`
}

type Manager struct {
	mu          sync.Mutex
	dir         string
	trial       *Trial
	model       *Model
	opt         Optimizer
	set         EvaluationSet
	log         *os.File
	spentBefore float64
	budget      float64
	lastRecord  time.Time
	generation  uint64
}

func writeJSON(path string, v any) error {
	b, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return err
	}
	f, err := os.CreateTemp(filepath.Dir(path), ".write-*")
	if err != nil {
		return err
	}
	tmp := f.Name()
	defer os.Remove(tmp)
	if _, err = f.Write(b); err != nil {
		f.Close()
		return err
	}
	if err = f.Sync(); err != nil {
		f.Close()
		return err
	}
	if err = f.Close(); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

func NewManager(dir string) (*Manager, error) {
	if err := os.MkdirAll(dir, 0755); err != nil {
		return nil, err
	}
	m := &Manager{dir: dir, set: FrozenEvaluation(), budget: 3600}
	// Freeze the protocol on disk before any trial is initialized.
	path := filepath.Join(dir, "evaluation.json")
	if b, err := os.ReadFile(path); err == nil {
		var old EvaluationSet
		if err = json.Unmarshal(b, &old); err != nil {
			return nil, err
		}
		if old.Hash != m.set.Hash {
			return nil, fmt.Errorf("evaluation protocol differs; use a new data directory")
		}
	} else if !os.IsNotExist(err) {
		return nil, err
	} else if err = writeJSON(path, m.set); err != nil {
		return nil, err
	}
	trials, err := m.listTrials()
	if err != nil {
		return nil, err
	}
	for _, tr := range trials {
		m.spentBefore += tr.Seconds
		if tr.Status == "running" {
			tr.Status = "interrupted"
			if err = writeJSON(filepath.Join(dir, tr.ID, "summary.json"), tr); err != nil {
				return nil, err
			}
		}
	}
	return m, nil
}

func (m *Manager) listTrials() ([]Trial, error) {
	entries, err := os.ReadDir(m.dir)
	if err != nil {
		return nil, err
	}
	out := []Trial{}
	for _, e := range entries {
		if !e.IsDir() || !strings.HasPrefix(e.Name(), "trial-") {
			continue
		}
		b, err := os.ReadFile(filepath.Join(m.dir, e.Name(), "summary.json"))
		if err != nil {
			return nil, err
		}
		var tr Trial
		if err = json.Unmarshal(b, &tr); err != nil {
			return nil, err
		}
		out = append(out, tr)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Started > out[j].Started })
	return out, nil
}

func validConfig(c Config) error {
	if c.Architecture != "" && c.Architecture != "rnn" && c.Architecture != "moe" {
		return fmt.Errorf("unknown architecture")
	}
	if c.Architecture == "moe" && c.Mode != "single" {
		return fmt.Errorf("MoE currently requires single-output mode")
	}
	if math.IsNaN(c.Rate) || math.IsInf(c.Rate, 0) || c.Rate <= 0 || c.Rate > 0.1 {
		return fmt.Errorf("learning rate must be in (0, 0.1]")
	}
	if c.Optimizer != "adam" && c.Optimizer != "sgd" {
		return fmt.Errorf("optimizer must be adam or sgd")
	}
	if c.Mode != "copy" && c.Mode != "gates" && c.Mode != "nested" && c.Mode != "multiple" && c.Mode != "curriculum" && c.Mode != "single" {
		return fmt.Errorf("unknown curriculum")
	}
	if c.MaxSeconds < 1 || c.MaxSeconds > 3600 || math.IsNaN(c.MaxSeconds) || math.IsInf(c.MaxSeconds, 0) {
		return fmt.Errorf("trial duration must be 1–3600 seconds")
	}
	if c.MaxSteps < 1 || c.MaxSteps > 10000000 {
		return fmt.Errorf("step limit must be 1–10000000")
	}
	return nil
}

func (m *Manager) event(kind string, data any) error {
	if m.log == nil {
		return fmt.Errorf("trial log is not open")
	}
	return json.NewEncoder(m.log).Encode(map[string]any{"at": time.Now().UTC().Format(time.RFC3339Nano), "event": kind, "trial_id": m.trial.ID, "step": m.trial.Step, "active_seconds": m.trial.Seconds, "data": data})
}

func (m *Manager) summary() error {
	return writeJSON(filepath.Join(m.dir, m.trial.ID, "summary.json"), m.trial)
}

func (m *Manager) checkpoint(label string, minute int) (Snapshot, error) {
	name := fmt.Sprintf("step-%09d-%d.json", m.trial.Step, time.Now().UnixNano())
	if minute >= 0 {
		name = fmt.Sprintf("minute-%03d.json", minute)
	}
	c := Checkpoint{"tiny-logic.checkpoint.v1", m.trial.ID, m.trial.Config, m.trial.Step, m.trial.Seconds, m.set.Protocol, m.set.Hash, copyValues(m.model.Weights), m.opt.Clone()}
	path := filepath.Join(m.dir, m.trial.ID, name)
	if _, err := os.Stat(path); err == nil {
		return Snapshot{}, fmt.Errorf("checkpoint already exists: %s", name)
	} else if !os.IsNotExist(err) {
		return Snapshot{}, err
	}
	if err := writeJSON(path, c); err != nil {
		return Snapshot{}, err
	}
	s := Snapshot{name, label, c.Step, c.Seconds, minute}
	m.trial.Snapshots = append(m.trial.Snapshots, s)
	if err := m.event("checkpoint", s); err != nil {
		return s, err
	}
	return s, m.summary()
}

func (m *Manager) Start(c Config) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if err := validConfig(c); err != nil {
		return err
	}
	if m.trial != nil && (m.trial.Status == "running" || m.trial.Status == "paused") {
		return fmt.Errorf("stop the current trial before starting another")
	}
	if m.trial != nil {
		m.spentBefore += m.trial.Seconds
		m.trial = nil
	}
	if m.spentBefore >= m.budget {
		return fmt.Errorf("the configured total training allowance is used")
	}
	if m.log != nil {
		m.log.Close()
		m.log = nil
	}
	id := "trial-" + time.Now().UTC().Format("20060102-150405.000000000")
	if err := os.Mkdir(filepath.Join(m.dir, id), 0755); err != nil {
		return err
	}
	f, err := os.OpenFile(filepath.Join(m.dir, id, "events.jsonl"), os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0644)
	if err != nil {
		return err
	}
	m.log = f
	m.set = EvaluationForConfig(c)
	if err = writeJSON(filepath.Join(m.dir, id, "evaluation.json"), m.set); err != nil {
		f.Close()
		return err
	}
	host, _ := os.Hostname()
	m.trial = &Trial{ID: id, Host: host + " / " + runtime.GOOS + " " + runtime.GOARCH, Started: time.Now().UTC().Format(time.RFC3339Nano), Status: "paused", Config: c, Protocol: m.set.Protocol, EvaluationHash: m.set.Hash, History: []Point{}, Snapshots: []Snapshot{}}
	m.model = ModelForConfig(c)
	m.opt = OptimizerForSize(c.Optimizer, c.Rate, len(m.model.Weights))
	if err = m.event("start", c); err != nil {
		return err
	}
	if _, err = m.checkpoint("Initialization · minute 0", 0); err != nil {
		return err
	}
	m.trial.Status = "running"
	m.lastRecord = time.Now()
	if err = m.summary(); err != nil {
		m.trial.Status = "failed"
		return err
	}
	m.generation++
	go m.work(id, m.generation)
	return nil
}

func (m *Manager) fail(err error) {
	m.trial.Status = "failed"
	m.trial.Error = err.Error()
	_ = m.event("failure", err.Error())
	_ = m.summary()
}

func (m *Manager) work(id string, generation uint64) {
	for {
		m.mu.Lock()
		if m.trial == nil || m.trial.ID != id || m.trial.Status != "running" || m.generation != generation {
			m.mu.Unlock()
			return
		}
		tr := m.trial
		if tr.Step >= tr.Config.MaxSteps || tr.Seconds >= tr.Config.MaxSeconds || m.spentBefore+tr.Seconds >= m.budget {
			tr.Status = "completed"
			_, err := m.checkpoint("Trial complete", -1)
			if err != nil {
				m.fail(err)
			} else {
				_ = m.event("completed", map[string]any{"loss": tr.Loss})
				_ = m.log.Sync()
			}
			m.mu.Unlock()
			return
		}
		start := time.Now()
		e := Sample(tr.Config.Seed, tr.Step, tr.Config.Mode)
		p, err := m.model.Forward(e.Program)
		if err != nil {
			m.fail(err)
			m.mu.Unlock()
			return
		}
		loss := Loss(p, e.Targets)
		g := m.model.backward(p, e.Targets, false).Gradient
		if math.IsNaN(loss) || math.IsInf(loss, 0) {
			m.fail(fmt.Errorf("non-finite loss"))
			m.mu.Unlock()
			return
		}
		_, norm, _ := m.opt.Apply(m.model, g)
		if math.IsNaN(norm) || math.IsInf(norm, 0) {
			m.fail(fmt.Errorf("non-finite gradient"))
			m.mu.Unlock()
			return
		}
		tr.Step++
		tr.LastProgram = e.Program
		tr.Loss = loss
		if tr.Step%500 == 0 || tr.Step == 1 {
			scores := ScoreModel(m.model, m.set, false)
			s := scores[0]
			point := Point{tr.Step, tr.Seconds + time.Since(start).Seconds(), s.Loss, s.Accuracy}
			tr.History = append(tr.History, point)
			if err = m.event("development", point); err != nil {
				m.fail(err)
				m.mu.Unlock()
				return
			}
		}
		oldMinute := int(tr.Seconds / 60)
		tr.Seconds += time.Since(start).Seconds()
		if int(tr.Seconds/60) > oldMinute {
			minute := int(tr.Seconds / 60)
			if _, err = m.checkpoint(fmt.Sprintf("Minute %d", minute), minute); err != nil {
				m.fail(err)
				m.mu.Unlock()
				return
			}
		}
		if time.Since(m.lastRecord) >= 2*time.Second {
			m.lastRecord = time.Now()
			if err = m.summary(); err != nil {
				m.fail(err)
				m.mu.Unlock()
				return
			}
		}
		m.mu.Unlock()
		// Yield between steps so debugger and control requests remain responsive.
		runtime.Gosched()
	}
}

func (m *Manager) Pause() error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.trial == nil {
		return fmt.Errorf("no active trial")
	}
	if m.trial.Status != "running" {
		return nil
	}
	m.generation++
	m.trial.Status = "paused"
	if err := m.event("paused", nil); err != nil {
		return err
	}
	_, err := m.checkpoint("Paused", -1)
	return err
}

func (m *Manager) Resume() error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.trial == nil || m.trial.Status != "paused" {
		return fmt.Errorf("no paused trial")
	}
	if m.trial.Seconds >= m.trial.Config.MaxSeconds || m.trial.Step >= m.trial.Config.MaxSteps || m.spentBefore+m.trial.Seconds >= m.budget {
		return fmt.Errorf("trial or total training limit reached")
	}
	m.trial.Status = "running"
	if err := m.event("resumed", nil); err != nil {
		m.trial.Status = "paused"
		return err
	}
	if err := m.summary(); err != nil {
		m.trial.Status = "paused"
		return err
	}
	m.generation++
	go m.work(m.trial.ID, m.generation)
	return nil
}

func (m *Manager) Stop() error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.trial == nil {
		return nil
	}
	if m.trial.Status != "running" && m.trial.Status != "paused" {
		return nil
	}
	m.generation++
	m.trial.Status = "stopped"
	if err := m.event("stopped", nil); err != nil {
		return err
	}
	_, err := m.checkpoint("Stopped", -1)
	return err
}

func (m *Manager) Save() (Snapshot, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.trial == nil {
		return Snapshot{}, fmt.Errorf("no trial")
	}
	return m.checkpoint("Saved", -1)
}

func safeName(name string) bool {
	return name != "" && filepath.Base(name) == name && name != "." && name != ".." && !strings.ContainsAny(name, "/\\")
}

func (m *Manager) readCheckpoint(id, name string) (Checkpoint, error) {
	var c Checkpoint
	if !safeName(id) || !strings.HasPrefix(id, "trial-") || !safeName(name) || !strings.HasSuffix(name, ".json") {
		return c, fmt.Errorf("invalid checkpoint name")
	}
	b, err := os.ReadFile(filepath.Join(m.dir, id, name))
	if err != nil {
		return c, err
	}
	if err = json.Unmarshal(b, &c); err != nil {
		return c, err
	}
	set := EvaluationForConfig(c.Config)
	size := CountForConfig(c.Config)
	if c.Schema != "tiny-logic.checkpoint.v1" || c.TrialID != id || len(c.Weights) != size || c.Protocol != set.Protocol || c.EvaluationHash != set.Hash || len(c.Optimizer.M) != size || len(c.Optimizer.V) != size {
		return c, fmt.Errorf("incompatible checkpoint")
	}
	if err = validConfig(c.Config); err != nil {
		return c, err
	}
	for _, a := range [][]float64{c.Weights, c.Optimizer.M, c.Optimizer.V} {
		for _, v := range a {
			if math.IsNaN(v) || math.IsInf(v, 0) {
				return c, fmt.Errorf("checkpoint contains non-finite values")
			}
		}
	}
	return c, nil
}

// Resume after a server restart; rewind within an existing trial is prohibited.
func (m *Manager) Load(id, name string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.trial != nil && (m.trial.Status == "running" || m.trial.Status == "paused") {
		return fmt.Errorf("stop the current trial before loading a saved trial")
	}
	c, err := m.readCheckpoint(id, name)
	if err != nil {
		return err
	}
	b, err := os.ReadFile(filepath.Join(m.dir, id, "summary.json"))
	if err != nil {
		return err
	}
	var tr Trial
	if err = json.Unmarshal(b, &tr); err != nil {
		return err
	}
	if len(tr.Snapshots) == 0 || tr.Snapshots[len(tr.Snapshots)-1].File != name {
		return fmt.Errorf("resume uses the latest checkpoint; older checkpoints remain available for replay")
	}
	// Keep already consumed time after an interruption charged to the allowance.
	tr.Seconds = math.Max(tr.Seconds, c.Seconds)
	tr.Step = c.Step
	tr.Status = "paused"
	trials, err := m.listTrials()
	if err != nil {
		return err
	}
	spent := 0.0
	for _, t := range trials {
		if t.ID != id {
			spent += t.Seconds
		}
	}
	if m.log != nil {
		m.log.Close()
	}
	m.log, err = os.OpenFile(filepath.Join(m.dir, id, "events.jsonl"), os.O_APPEND|os.O_WRONLY, 0644)
	if err != nil {
		return err
	}
	m.spentBefore = spent
	m.trial = &tr
	m.model = &Model{Weights: c.Weights}
	m.opt = c.Optimizer
	m.set = EvaluationForConfig(c.Config)
	if err = m.event("loaded", name); err != nil {
		return err
	}
	return m.summary()
}

func (m *Manager) Inspect(program, id, name string) (Trace, error) {
	if len(program) > 256 {
		return Trace{}, fmt.Errorf("replay is limited to 256 characters so full traces stay responsive")
	}
	m.mu.Lock()
	model := NewModel(1)
	opt := NewOptimizer("sgd", 0.01)
	seed := int64(1)
	step := 0
	source := "Random initialization · isolated preview"
	mode := ""
	if name != "" {
		c, err := m.readCheckpoint(id, name)
		if err != nil {
			m.mu.Unlock()
			return Trace{}, err
		}
		model = &Model{Weights: c.Weights}
		opt = c.Optimizer
		seed = c.Config.Seed
		step = c.Step
		mode = c.Config.Mode
		source = id + " / " + name + " · isolated preview"
	} else if m.model != nil {
		model = &Model{Weights: copyValues(m.model.Weights)}
		opt = m.opt.Clone()
		seed = m.trial.Config.Seed
		step = m.trial.Step
		mode = m.trial.Config.Mode
		source = m.trial.ID + " · isolated preview"
	}
	m.mu.Unlock()
	if mode == "single" {
		return PreviewSingle(model, opt, program, seed, step, source)
	}
	return Preview(model, opt, program, seed, step, source)
}

func (m *Manager) Evaluate() ([]Score, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.trial == nil {
		return nil, fmt.Errorf("no trial to evaluate")
	}
	if m.trial.Status == "running" {
		return nil, fmt.Errorf("pause training before evaluating withheld tests")
	}
	s := ScoreModel(m.model, m.set, true)
	m.trial.Scores = s
	m.trial.EvaluatedStep = m.trial.Step
	if err := m.event("heldout_evaluation", s); err != nil {
		return nil, err
	}
	return s, m.summary()
}
