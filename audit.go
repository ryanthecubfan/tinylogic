package main

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
)

type AuditedCheckpoint struct {
	Snapshot    Snapshot `json:"snapshot"`
	Development Score    `json:"development"`
}

type CheckpointAudit struct {
	TrialID        string              `json:"trial_id"`
	EvaluationHash string              `json:"evaluation_hash"`
	SelectionRule  string              `json:"selection_rule"`
	Scope          string              `json:"scope"`
	Checkpoints    []AuditedCheckpoint `json:"checkpoints"`
	Best           AuditedCheckpoint   `json:"best"`
}

// AuditTrial is read-only. It never starts a Manager, changes a trial summary,
// trains weights, or evaluates the reserved test groups.
func AuditTrial(dir string) (CheckpointAudit, error) {
	var tr Trial
	var report CheckpointAudit
	b, err := os.ReadFile(filepath.Join(dir, "summary.json"))
	if err != nil {
		return report, err
	}
	if err = json.Unmarshal(b, &tr); err != nil {
		return report, err
	}
	set := EvaluationForConfig(tr.Config)
	if tr.EvaluationHash != set.Hash || tr.Protocol != set.Protocol {
		return report, fmt.Errorf("trial evaluation protocol mismatch")
	}
	if len(tr.Snapshots) == 0 {
		return report, fmt.Errorf("trial has no snapshots")
	}
	report = CheckpointAudit{TrialID: tr.ID, EvaluationHash: set.Hash,
		SelectionRule: "highest development accuracy, then lowest loss, then earliest snapshot order",
		Scope:         "known-shape single-output development only; reserved test groups untouched"}
	for _, snap := range tr.Snapshots {
		if !safeName(snap.File) {
			return report, fmt.Errorf("unsafe checkpoint filename")
		}
		b, err = os.ReadFile(filepath.Join(dir, snap.File))
		if err != nil {
			return report, err
		}
		var c Checkpoint
		if err = json.Unmarshal(b, &c); err != nil {
			return report, err
		}
		if c.TrialID != tr.ID || c.EvaluationHash != set.Hash || c.Protocol != set.Protocol || len(c.Weights) != CountForConfig(tr.Config) || c.Step != snap.Step {
			return report, fmt.Errorf("checkpoint metadata mismatch: %s", snap.File)
		}
		for _, w := range c.Weights {
			if math.IsNaN(w) || math.IsInf(w, 0) {
				return report, fmt.Errorf("non-finite weights")
			}
		}
		scores := ScoreModel(&Model{Weights: c.Weights}, set, false)
		entry := AuditedCheckpoint{snap, scores[0]}
		if len(report.Checkpoints) == 0 || entry.Development.Accuracy > report.Best.Development.Accuracy ||
			(entry.Development.Accuracy == report.Best.Development.Accuracy && entry.Development.Loss < report.Best.Development.Loss) {
			report.Best = entry
		}
		report.Checkpoints = append(report.Checkpoints, entry)
	}
	return report, nil
}

func WriteAudit(dir, output string) error {
	report, err := AuditTrial(dir)
	if err != nil {
		return err
	}
	b, err := json.MarshalIndent(report, "", "  ")
	if err != nil {
		return err
	}
	f, err := os.OpenFile(output, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0644)
	if err != nil {
		return err
	}
	_, err = f.Write(append(b, '\n'))
	closeErr := f.Close()
	if err != nil {
		return err
	}
	if closeErr != nil {
		return closeErr
	}
	fmt.Printf("Audited %d snapshots. Best: %s, development %.2f%% (%d/%d), loss %.6f.\nReport: %s\n",
		len(report.Checkpoints), report.Best.Snapshot.File, 100*report.Best.Development.Accuracy,
		report.Best.Development.Correct, report.Best.Development.Count, report.Best.Development.Loss, output)
	return nil
}
