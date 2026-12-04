package main

import (
	"bytes"
	"errors"
	"flag"
	"strings"
	"testing"
)

func TestParseArgs(t *testing.T) {
	tests := []struct {
		name    string
		args    []string
		want    cliOptions
		wantErr error  // matched with errors.Is when set
		errText string // substring of the error when set
	}{
		{
			name: "defaults",
			args: nil,
			want: cliOptions{Query: defaultQuery, File: defaultFile},
		},
		{
			name: "demo",
			args: []string{"--demo"},
			want: cliOptions{Query: defaultQuery, File: defaultFile, Demo: true},
		},
		{
			name: "short flags",
			args: []string{"-q", "What is this?", "-f", "notes.txt"},
			want: cliOptions{Query: "What is this?", File: "notes.txt"},
		},
		{
			name: "long flags with double dash",
			args: []string{"--query", "Summarize", "--file", "docs/a.txt"},
			want: cliOptions{Query: "Summarize", File: "docs/a.txt"},
		},
		{
			name: "equals syntax",
			args: []string{"--query=Why?", "-f=b.txt"},
			want: cliOptions{Query: "Why?", File: "b.txt"},
		},
		{
			name: "only query keeps default file",
			args: []string{"-q", "Hello"},
			want: cliOptions{Query: "Hello", File: defaultFile},
		},
		{
			name: "only file keeps default query",
			args: []string{"--file", "mine.txt"},
			want: cliOptions{Query: defaultQuery, File: "mine.txt"},
		},
		{
			name:    "help",
			args:    []string{"-h"},
			wantErr: flag.ErrHelp,
		},
		{
			name:    "unknown flag",
			args:    []string{"--nope"},
			errText: "flag provided but not defined",
		},
		{
			name:    "missing value",
			args:    []string{"-q"},
			errText: "flag needs an argument",
		},
		{
			name:    "stray positional argument",
			args:    []string{"-q", "a", "extra"},
			errText: "unexpected arguments: extra",
		},
		{
			name:    "empty query",
			args:    []string{"-q", "  "},
			errText: "question must not be empty",
		},
		{
			name:    "empty file",
			args:    []string{"-f", ""},
			errText: "file path must not be empty",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var out bytes.Buffer
			got, err := parseArgs("rag", tt.args, &out)

			if tt.wantErr == nil && tt.errText == "" {
				if err != nil {
					t.Fatalf("unexpected error: %v", err)
				}
				if got != tt.want {
					t.Fatalf("got %+v, want %+v", got, tt.want)
				}
				return
			}

			if err == nil {
				t.Fatalf("expected an error, got options %+v", got)
			}
			if tt.wantErr != nil && !errors.Is(err, tt.wantErr) {
				t.Fatalf("got error %v, want %v", err, tt.wantErr)
			}
			if tt.errText != "" && !strings.Contains(err.Error(), tt.errText) {
				t.Fatalf("error %q does not contain %q", err.Error(), tt.errText)
			}
		})
	}
}

func TestParseArgsHelpPrintsUsage(t *testing.T) {
	var out bytes.Buffer
	if _, err := parseArgs("rag", []string{"--help"}, &out); !errors.Is(err, flag.ErrHelp) {
		t.Fatalf("got error %v, want flag.ErrHelp", err)
	}
	usage := out.String()
	for _, want := range []string{"Usage: rag", "-q", "-query", "-f", "-file", defaultFile, "rag --demo"} {
		if !strings.Contains(usage, want) {
			t.Errorf("usage does not mention %q:\n%s", want, usage)
		}
	}
}
