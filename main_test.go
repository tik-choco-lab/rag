package main

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tik-choco-lab/rag/internal/config"
	"github.com/tik-choco-lab/rag/pkg/content"
	"github.com/tik-choco-lab/rag/pkg/store"
)

func TestRunCLIMissingDocument(t *testing.T) {
	path := filepath.Join(t.TempDir(), "missing.txt")
	stderr, writer, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	defer stderr.Close()
	defer writer.Close()

	originalArgs, originalStderr := os.Args, os.Stderr
	t.Cleanup(func() {
		os.Args, os.Stderr = originalArgs, originalStderr
	})
	os.Args, os.Stderr = []string{"rag", "-f", path}, writer

	exitCode := runCLI(time.Second)
	if err := writer.Close(); err != nil {
		t.Fatal(err)
	}
	output, err := io.ReadAll(stderr)
	if err != nil {
		t.Fatal(err)
	}
	if exitCode != 1 || !strings.HasPrefix(string(output), "Error: Failed to read file:") {
		t.Fatalf("runCLI returned %d with stderr %q, want exit 1 and an error without a timestamp", exitCode, output)
	}
}

func TestNormalizeStoreType(t *testing.T) {
	tests := []struct {
		value   string
		want    string
		wantErr string
	}{
		{value: "", want: "json"},
		{value: "json", want: "json"},
		{value: "JSON", want: "json"},
		{value: "postgres", want: "postgres"},
		{value: "Postgres", want: "postgres"},
		{value: "postgresql", wantErr: `unknown store_type "postgresql". Allowed values are json and postgres (case-insensitive)`},
	}
	for _, tt := range tests {
		t.Run(tt.value, func(t *testing.T) {
			got, err := normalizeStoreType(tt.value)
			var gotErr string
			if err != nil {
				gotErr = err.Error()
			}
			if got != tt.want || gotErr != tt.wantErr {
				t.Errorf("normalizeStoreType(%q) = (%q, %q), want (%q, %q)", tt.value, got, gotErr, tt.want, tt.wantErr)
			}
		})
	}
}

func TestBuildPostgresDSN(t *testing.T) {
	tests := []struct {
		name     string
		password string
		want     string
	}{
		{"space", "two words", `host='local host' port='5432' user='reader' password='two words' dbname='team\'s\\ data' sslmode='disable'`},
		{"quote", "it's", `host='local host' port='5432' user='reader' password='it\'s' dbname='team\'s\\ data' sslmode='disable'`},
		{"backslash", `end\`, `host='local host' port='5432' user='reader' password='end\\' dbname='team\'s\\ data' sslmode='disable'`},
		{"empty", "", `host='local host' port='5432' user='reader' password='' dbname='team\'s\\ data' sslmode='disable'`},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			pg := config.PostgresConfig{
				Host: "local host", Port: 5432, User: "reader", Password: tt.password,
				DBName: `team's\ data`, SSLMode: "disable",
			}
			if got := buildPostgresDSN(pg); got != tt.want {
				t.Errorf("buildPostgresDSN() = %q, want %q", got, tt.want)
			}
		})
	}
}

func TestPrintSearchResultsEmpty(t *testing.T) {
	var out strings.Builder
	if printSearchResults(&out, nil) {
		t.Fatal("empty search results should skip chat")
	}
	if strings.Contains(out.String(), "Sources:") {
		t.Fatalf("empty search printed sources: %q", out.String())
	}
	for _, want := range []string{"No passages matched", "retrieval.threshold", "rephrasing"} {
		if !strings.Contains(out.String(), want) {
			t.Errorf("empty search message %q should contain %q", out.String(), want)
		}
	}
}

func TestPrintAnswerSources(t *testing.T) {
	prefix := strings.Repeat("界", searchSliceLen)
	results := []content.SearchResult{
		{DocID: "z.txt", Text: prefix + " omitted from excerpt"},
		{DocID: "a.txt", Text: "Second passage."},
	}

	prompt := buildPrompt(results, "What happened?")
	if !strings.Contains(prompt, results[0].Text+"\n---\n"+results[1].Text+"\n---\n") {
		t.Fatalf("prompt did not include both passages in order: %q", prompt)
	}
	var out strings.Builder
	printAnswer(&out, "Canned answer.", results)
	want := "\nAnswer:\nCanned answer.\n\nSources:\n- z.txt: " + prefix + "…\n- a.txt: Second passage.\n"
	if out.String() != want {
		t.Fatalf("answer output = %q, want %q", out.String(), want)
	}
}

func TestReadDocumentMissingFile(t *testing.T) {
	missing := filepath.Join(t.TempDir(), "missing.txt")

	_, err := readDocument(missing)
	if err == nil {
		t.Fatal("expected an error for a missing file")
	}
	if !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("error should wrap fs.ErrNotExist: %v", err)
	}
	msg := err.Error()
	for _, want := range []string{missing, "does not exist", "-f <path>"} {
		if !strings.Contains(msg, want) {
			t.Errorf("message missing %q:\n%s", want, msg)
		}
	}
}

func TestReadDocumentExistingFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), "doc.txt")
	if err := os.WriteFile(path, []byte("hello"), 0o644); err != nil {
		t.Fatal(err)
	}

	text, err := readDocument(path)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if text != "hello" {
		t.Errorf("got %q, want %q", text, "hello")
	}
}

func TestMissingAPIKeyMessage(t *testing.T) {
	msg := missingAPIKeyMessage()
	for _, want := range []string{
		`export OPENAI_API_KEY="YOUR_API_KEY"`,
		"api.api_key in config.json",
		"config.example.json",
	} {
		if !strings.Contains(msg, want) {
			t.Errorf("message missing %q:\n%s", want, msg)
		}
	}
}

func TestMissingConfigMessageNotExist(t *testing.T) {
	_, statErr := os.Stat(filepath.Join(t.TempDir(), "config.json"))
	msg := missingConfigMessage("config.json", statErr)
	for _, want := range []string{
		"config.json was not found",
		"cp config.example.json config.json",
		"api.api_key",
		"OPENAI_API_KEY",
	} {
		if !strings.Contains(msg, want) {
			t.Errorf("message missing %q:\n%s", want, msg)
		}
	}
}

func TestMissingConfigMessageSyntaxError(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "config.json")
	data := []byte("{\n  \"api\": {\n    \"model\": \"x\",\n  }\n}\n")
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatal(err)
	}
	var v map[string]any
	err := json.Unmarshal(data, &v)
	var syntaxErr *json.SyntaxError
	if !errors.As(err, &syntaxErr) {
		t.Fatalf("expected a JSON syntax error, got %v", err)
	}

	msg := missingConfigMessage(path, err)
	example := filepath.Join(dir, "config.example.json")
	for _, want := range []string{
		path + " is not valid",
		"line 4, column 3",
		example,
		"cp " + example + " " + path,
	} {
		if !strings.Contains(msg, want) {
			t.Errorf("message missing %q:\n%s", want, msg)
		}
	}
}

func TestPostgresInitErrorMessage(t *testing.T) {
	pg := config.PostgresConfig{
		Host:     "db.invalid",
		Port:     5432,
		User:     "rag",
		Password: "s3cret-pass",
		DBName:   "rag_db",
		SSLMode:  "disable",
	}
	err := errors.New("dial tcp: lookup db.invalid: no such host (password=s3cret-pass)")

	msg := postgresInitErrorMessage(pg, err)

	if strings.Contains(msg, pg.Password) {
		t.Fatalf("message must not contain the password: %s", msg)
	}
	for _, want := range []string{
		"no such host",
		"postgres.host",
		"postgres.port",
		"postgres.user",
		"postgres.password",
		"postgres.dbname",
		"postgres.sslmode",
		"POSTGRES_*",
		"store_type",
		"JSON store",
		`host="db.invalid"`,
	} {
		if !strings.Contains(msg, want) {
			t.Errorf("message missing %q:\n%s", want, msg)
		}
	}
}

func TestJSONRecencySearchUsesFileModificationTime(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	storePath := filepath.Join(dir, "store.json")
	dataStore := store.NewJSONStore(storePath)
	newerPath := filepath.Join(dir, "newer.txt")
	olderPath := filepath.Join(dir, "older.txt")
	newerTime := time.Date(2025, time.April, 2, 12, 0, 0, 0, time.UTC)

	for _, doc := range []struct {
		path      string
		modTime   time.Time
		embedding []float32
	}{
		{newerPath, newerTime, []float32{0.9, 0.1}},
		{olderPath, newerTime.Add(-48 * time.Hour), []float32{1, 0}},
	} {
		if err := os.WriteFile(doc.path, []byte("A short passage."), 0o600); err != nil {
			t.Fatal(err)
		}
		if err := os.Chtimes(doc.path, doc.modTime, doc.modTime); err != nil {
			t.Fatal(err)
		}
		rawText, err := readDocument(doc.path)
		if err != nil {
			t.Fatal(err)
		}
		metadata, err := documentMetadata(doc.path)
		if err != nil {
			t.Fatal(err)
		}
		embed := func(context.Context, []string) ([][]float32, error) {
			return [][]float32{doc.embedding}, nil
		}
		if err := dataStore.AddDocument(ctx, doc.path, rawText, metadata, 100, 0, embed); err != nil {
			t.Fatal(err)
		}
	}

	dataStore = store.NewJSONStore(storePath)
	options := store.SearchOptions{TopK: 2, Metadata: map[string]string{"version": "v1.0"}}
	for _, check := range []struct {
		weight float32
		first  string
	}{
		{0, olderPath},
		{0.5, newerPath},
	} {
		options.RecencyWeight = check.weight
		results, err := dataStore.RecencySearch(ctx, []float32{1, 0}, options)
		if err != nil {
			t.Fatal(err)
		}
		if len(results) != 2 || results[0].DocID != check.first {
			t.Errorf("recency weight %g: got %v, want two results with %s first", check.weight, results, check.first)
		}
	}
}
