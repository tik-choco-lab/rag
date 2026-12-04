package main

import (
	"bytes"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

const queryTestCredential = "synthetic-query-test-secret"
const chatFailureTestMode = -1

func TestQueryEmbeddingCLI(t *testing.T) {
	if mode := os.Getenv("RAG_TEST_QUERY_STATUS"); mode != "" {
		status, err := strconv.Atoi(mode)
		if err != nil {
			t.Fatal(err)
		}
		http.DefaultTransport = &queryTestTransport{queryStatus: status}
		os.Args = []string{"rag", "-f", "notes.txt", "-q", "What is in the document?"}
		main()
		os.Exit(0)
	}

	for _, status := range []int{http.StatusOK, http.StatusNoContent, http.StatusUnauthorized, http.StatusServiceUnavailable, chatFailureTestMode} {
		t.Run(strconv.Itoa(status), func(t *testing.T) {
			dir := t.TempDir()
			if err := os.WriteFile(filepath.Join(dir, "notes.txt"), []byte("A passage for the search results."), 0o600); err != nil {
				t.Fatal(err)
			}
			var stdout, stderr bytes.Buffer
			cmd := exec.Command(os.Args[0], "-test.run=^TestQueryEmbeddingCLI$")
			cmd.Dir = dir
			cmd.Env = append(os.Environ(),
				"RAG_TEST_QUERY_STATUS="+strconv.Itoa(status),
				"OPENAI_API_KEY="+queryTestCredential,
				"OPENAI_API_BASE_URL=https://user:"+queryTestCredential+"@example.invalid/v1",
				"OPENAI_MODEL=test-chat",
				"OPENAI_EMBEDDING_MODEL=test-embedding",
			)
			cmd.Stdout, cmd.Stderr = &stdout, &stderr
			err := cmd.Run()
			if strings.Contains(stdout.String()+stderr.String(), queryTestCredential) {
				t.Fatal("CLI output exposed a credential")
			}
			if status == http.StatusNoContent {
				if err != nil || !strings.Contains(stdout.String(), "No passages matched") ||
					strings.Contains(stdout.String(), "Sources:") || strings.Contains(stdout.String(), "Answer:") {
					t.Fatalf("expected only no-match guidance, got %v\nstdout: %s\nstderr: %s", err, &stdout, &stderr)
				}
				return
			}
			if status == http.StatusOK {
				if err != nil || !strings.Contains(stdout.String(), "--- Search Results ---") {
					t.Fatalf("expected successful search, got %v\nstdout: %s\nstderr: %s", err, &stdout, &stderr)
				}
				if !strings.Contains(stdout.String(), "Answer:\nStub answer\n\nSources:\n- notes.txt: A passage for the search results.") {
					t.Fatalf("expected the answer and its source, got %q", stdout.String())
				}
				return
			}
			if exitErr, ok := err.(*exec.ExitError); !ok || exitErr.ExitCode() != 1 {
				t.Fatalf("expected exit status 1, got %v", err)
			}
			if status == chatFailureTestMode {
				if !strings.Contains(stderr.String(), "Answer generation failed") {
					t.Errorf("expected an answer-generation error, got %q", stderr.String())
				}
				for _, want := range []string{"--- Search Results ---", "A passage for the search results."} {
					if !strings.Contains(stdout.String(), want) {
						t.Errorf("stdout should contain %q, got %q", want, stdout.String())
					}
				}
				return
			}
			for _, want := range []string{
				fmt.Sprintf("Query embedding failed (HTTP %d)", status),
				"Check that api.embedding_model is supported by the provider at api.base_url",
				"OPENAI_EMBEDDING_MODEL", "OPENAI_API_BASE_URL",
			} {
				if !strings.Contains(stderr.String(), want) {
					t.Errorf("stderr should contain %q, got %q", want, stderr.String())
				}
			}
			if got := strings.Contains(stderr.String(), "retry the same command"); got != (status == http.StatusServiceUnavailable) {
				t.Errorf("unexpected retry guidance for HTTP %d: %s", status, &stderr)
			}
		})
	}
}

type queryTestTransport struct {
	queryStatus int
	embeddings  int
}

func (s *queryTestTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	defer req.Body.Close()
	status := http.StatusOK
	var body string
	switch req.URL.Path {
	case "/v1/embeddings":
		s.embeddings++
		body = `{"data":[{"embedding":[1,0]}]}`
		if s.embeddings == 2 {
			switch s.queryStatus {
			case http.StatusOK, chatFailureTestMode:
			case http.StatusNoContent:
				body = `{"data":[{"embedding":[0,1]}]}`
			default:
				status = s.queryStatus
				body = fmt.Sprintf(`{"error":{"message":%q}}`, "Rejected credential "+queryTestCredential)
			}
		}
	case "/v1/chat/completions":
		if s.queryStatus == chatFailureTestMode {
			return nil, fmt.Errorf("synthetic chat failure: %s", queryTestCredential)
		}
		body = `{"choices":[{"message":{"content":"Stub answer"}}]}`
	default:
		return nil, fmt.Errorf("unexpected request path %q", req.URL.Path)
	}
	return &http.Response{
		StatusCode: status,
		Body:       io.NopCloser(strings.NewReader(body)),
	}, nil
}
