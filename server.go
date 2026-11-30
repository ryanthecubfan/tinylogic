package main

import (
	"context"
	"embed"
	"encoding/json"
	"fmt"
	"io/fs"
	"math"
	"net"
	"net/http"
	"net/url"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"syscall"
	"time"
)

//go:embed web/* example-trace.json
var assets embed.FS

func respond(w http.ResponseWriter, v any, err error) {
	w.Header().Set("Content-Type", "application/json")
	if err != nil {
		w.WriteHeader(http.StatusBadRequest)
		_ = json.NewEncoder(w).Encode(map[string]string{"error": err.Error()})
		return
	}
	_ = json.NewEncoder(w).Encode(v)
}

func body(r *http.Request, v any) error {
	d := json.NewDecoder(http.MaxBytesReader(nil, r.Body, 8192))
	d.DisallowUnknownFields()
	return d.Decode(v)
}

func handler(m *Manager) http.Handler {
	mux := http.NewServeMux()
	stackHandlers(mux, m.dir)
	mux.HandleFunc("/api/state", func(w http.ResponseWriter, r *http.Request) {
		m.mu.Lock()
		defer m.mu.Unlock()
		trials, err := m.listTrials()
		if err != nil {
			respond(w, nil, err)
			return
		}
		current := 0.0
		if m.trial != nil {
			current = m.trial.Seconds
			for i := range trials {
				if trials[i].ID == m.trial.ID {
					trials[i] = *m.trial
				}
			}
		}
		model := m.model
		if model == nil {
			model = NewModel(1)
		}
		respond(w, map[string]any{"trial": m.trial, "trials": trials, "budget_seconds": m.budget, "used_seconds": m.spentBefore + current, "parameter_count": len(model.Weights), "blocks": model.Layout(), "alphabet": model.Alphabet(), "protocol": m.set.Protocol, "evaluation_hash": m.set.Hash}, nil)
	})
	mux.HandleFunc("/api/demo", func(w http.ResponseWriter, r *http.Request) {
		b, _ := assets.ReadFile("example-trace.json")
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write(b)
	})
	mux.HandleFunc("/api/start", func(w http.ResponseWriter, r *http.Request) {
		var c Config
		err := body(r, &c)
		if err == nil {
			err = m.Start(c)
		}
		respond(w, map[string]bool{"ok": err == nil}, err)
	})
	mux.HandleFunc("/api/pause", func(w http.ResponseWriter, r *http.Request) {
		err := m.Pause()
		respond(w, map[string]bool{"ok": err == nil}, err)
	})
	mux.HandleFunc("/api/resume", func(w http.ResponseWriter, r *http.Request) {
		err := m.Resume()
		respond(w, map[string]bool{"ok": err == nil}, err)
	})
	mux.HandleFunc("/api/stop", func(w http.ResponseWriter, r *http.Request) {
		err := m.Stop()
		respond(w, map[string]bool{"ok": err == nil}, err)
	})
	mux.HandleFunc("/api/save", func(w http.ResponseWriter, r *http.Request) { s, err := m.Save(); respond(w, s, err) })
	mux.HandleFunc("/api/load", func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Trial string `json:"trial"`
			File  string `json:"file"`
		}
		err := body(r, &req)
		if err == nil {
			err = m.Load(req.Trial, req.File)
		}
		respond(w, map[string]bool{"ok": err == nil}, err)
	})
	mux.HandleFunc("/api/trace", func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Program string `json:"program"`
			Trial   string `json:"trial"`
			File    string `json:"file"`
		}
		err := body(r, &req)
		if err != nil {
			respond(w, nil, err)
			return
		}
		tr, err := m.Inspect(req.Program, req.Trial, req.File)
		respond(w, tr, err)
	})
	mux.HandleFunc("/api/evaluate", func(w http.ResponseWriter, r *http.Request) { s, err := m.Evaluate(); respond(w, s, err) })
	mux.HandleFunc("/api/intervene", func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Program      string       `json:"program"`
			Trial        string       `json:"trial"`
			File         string       `json:"file"`
			Intervention Intervention `json:"intervention"`
		}
		if err := body(r, &req); err != nil {
			respond(w, nil, err)
			return
		}
		result, err := m.Intervene(req.Program, req.Trial, req.File, req.Intervention)
		respond(w, result, err)
	})
	mux.HandleFunc("/api/checkpoint", func(w http.ResponseWriter, r *http.Request) {
		m.mu.Lock()
		defer m.mu.Unlock()
		c, err := m.readCheckpoint(r.URL.Query().Get("trial"), r.URL.Query().Get("file"))
		if err != nil {
			respond(w, nil, err)
			return
		}
		respond(w, struct {
			Checkpoint
			Blocks   []ParameterBlock `json:"parameter_blocks"`
			Alphabet string           `json:"alphabet"`
		}{c, (&Model{Weights: c.Weights}).Layout(), (&Model{Weights: c.Weights}).Alphabet()}, nil)
	})
	mux.HandleFunc("/api/download", func(w http.ResponseWriter, r *http.Request) {
		id, name := r.URL.Query().Get("trial"), r.URL.Query().Get("file")
		if !safeName(id) || !strings.HasPrefix(id, "trial-") || !safeName(name) {
			http.Error(w, "invalid file", 400)
			return
		}
		if name != "summary.json" && name != "events.jsonl" && !strings.HasSuffix(name, ".json") {
			http.Error(w, "invalid file", 400)
			return
		}
		w.Header().Set("Content-Disposition", fmt.Sprintf("attachment; filename=%q", name))
		http.ServeFile(w, r, filepath.Join(m.dir, id, name))
	})
	web, _ := fs.Sub(assets, "web")
	// Local source assets permit UI iteration while an existing training run continues.
	// The embedded copy remains the fallback for a standalone binary.
	if info, err := os.Stat("web/index.html"); err == nil && !info.IsDir() {
		web = os.DirFS("web")
	}
	mux.Handle("/", http.FileServer(http.FS(web)))
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Cache-Control", "no-store")
		w.Header().Set("X-Content-Type-Options", "nosniff")
		w.Header().Set("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'self'; base-uri 'self'")
		host, _, err := net.SplitHostPort(r.Host)
		if err != nil {
			host = r.Host
		}
		if host != "127.0.0.1" && host != "localhost" && host != "::1" {
			http.Error(w, "loopback host required", 403)
			return
		}
		mutating := strings.HasPrefix(r.URL.Path, "/api/") && r.URL.Path != "/api/state" && r.URL.Path != "/api/demo" && r.URL.Path != "/api/checkpoint" && r.URL.Path != "/api/download"
		if mutating && r.Method != "POST" {
			http.Error(w, "POST required", 405)
			return
		}
		if r.Method == "POST" {
			if origin := r.Header.Get("Origin"); origin != "" {
				u, err := url.Parse(origin)
				if err != nil || u.Host != r.Host {
					http.Error(w, "same origin required", 403)
					return
				}
			}
			if !strings.HasPrefix(r.Header.Get("Content-Type"), "application/json") {
				http.Error(w, "JSON required", 415)
				return
			}
		}
		mux.ServeHTTP(w, r)
	})
}

func Serve(addr, dir string) error {
	return ServeBudget(addr, dir, 3600)
}

func ServeBudget(addr, dir string, budget float64) error {
	if budget < 1 || budget > 86400 || math.IsNaN(budget) || math.IsInf(budget, 0) {
		return fmt.Errorf("budget must be 1 to 86400 seconds")
	}
	host, _, err := net.SplitHostPort(addr)
	if err != nil {
		return err
	}
	if host != "127.0.0.1" && host != "localhost" && host != "::1" {
		return fmt.Errorf("debugger must listen on loopback")
	}
	m, err := NewManager(dir)
	if err != nil {
		return err
	}
	m.budget = budget
	srv := &http.Server{Addr: addr, Handler: handler(m), ReadHeaderTimeout: 5 * time.Second}
	ln, err := net.Listen("tcp", addr)
	if err != nil {
		return err
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	go func() {
		<-ctx.Done()
		_ = m.Pause()
		shutdown, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_ = srv.Shutdown(shutdown)
	}()
	fmt.Printf("GödelQuark debugger: http://%s\nTrial log directory: %s\nLocal training allowance: %.0f / %.0f seconds consumed\n", addr, dir, m.spentBefore, m.budget)
	err = srv.Serve(ln)
	if err == http.ErrServerClosed {
		return nil
	}
	return err
}
