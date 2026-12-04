package main

import (
	"encoding/json"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tik-choco-lab/rag/internal/config"
	"github.com/tik-choco-lab/rag/pkg/content"
)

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
