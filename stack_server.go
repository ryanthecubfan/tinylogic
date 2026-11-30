package main

import (
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

func stackHandlers(mux *http.ServeMux, root string) {
	mux.HandleFunc("/api/stack-state", func(w http.ResponseWriter, r *http.Request) {
		entries, err := os.ReadDir(filepath.Join(root, "iterations"))
		if err != nil {
			respond(w, nil, err)
			return
		}
		trials := []any{}
		for _, e := range entries {
			if !e.IsDir() || !strings.HasPrefix(e.Name(), "neural-stack-") {
				continue
			}
			seeds := []any{}
			for seed := 1; seed <= 3; seed++ {
				dir := filepath.Join(root, "iterations", e.Name(), fmt.Sprintf("seed-%d", seed))
				files, err := os.ReadDir(dir)
				if err != nil {
					continue
				}
				snapshots := []string{}
				for _, f := range files {
					if strings.HasSuffix(f.Name(), ".json") && (strings.HasPrefix(f.Name(), "minute-") || strings.HasPrefix(f.Name(), "step-") || f.Name() == "selected.json") {
						snapshots = append(snapshots, f.Name())
					}
				}
				sort.Strings(snapshots)
				var results any
				raw, err := os.ReadFile(filepath.Join(dir, "results.json"))
				if err == nil {
					_ = json.Unmarshal(raw, &results)
				}
				seeds = append(seeds, map[string]any{"seed": seed, "snapshots": snapshots, "results": results})
			}
			trials = append(trials, map[string]any{"id": e.Name(), "seeds": seeds})
		}
		respond(w, map[string]any{"trials": trials}, nil)
	})
	mux.HandleFunc("/api/stack", func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Trial    string `json:"trial"`
			Seed     int    `json:"seed"`
			Snapshot string `json:"snapshot"`
			Program  string `json:"program"`
			Register []int  `json:"register,omitempty"`
		}
		if err := body(r, &req); err != nil {
			respond(w, nil, err)
			return
		}
		if !safeName(req.Trial) || !strings.HasPrefix(req.Trial, "neural-stack-") || req.Seed < 1 || req.Seed > 3 || !safeName(req.Snapshot) {
			respond(w, nil, fmt.Errorf("invalid stack checkpoint selection"))
			return
		}
		path := filepath.Join(root, "iterations", req.Trial, fmt.Sprintf("seed-%d", req.Seed), req.Snapshot)
		if strings.HasPrefix(req.Trial, "neural-stack-named-") {
			result, err := InspectNamedStack(path, req.Program, req.Register)
			respond(w, result, err)
			return
		}
		if len(req.Register) > 0 {
			respond(w, nil, fmt.Errorf("this legacy model has no named-input register"))
			return
		}
		result, err := InspectNeuralStack(path, req.Program)
		respond(w, result, err)
	})
	namedHandlers(mux, root)
}
