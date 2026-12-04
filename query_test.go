package main

import (
	"bufio"
	"bytes"
	"context"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"
)

const queryTestCredential = "synthetic-query-test-secret"
const chatFailureTestMode = -1
const demoTestMode = -2
const documentTimeoutTestMode = -3
const queryTimeoutTestMode = -4
const chatTimeoutTestMode = -5

var timeoutStages = map[int]string{
	documentTimeoutTestMode: "Document preparation",
	queryTimeoutTestMode:    "Query embedding",
	chatTimeoutTestMode:     "Answer generation",
}

func TestQueryEmbeddingCLI(t *testing.T) {
	if mode := os.Getenv("RAG_TEST_QUERY_STATUS"); mode != "" {
		status, err := strconv.Atoi(mode)
		if err != nil {
			t.Fatal(err)
		}
		http.DefaultTransport = &queryTestTransport{queryStatus: status}
		os.Args = []string{"rag", "-f", "notes.txt", "-q", "What is in the document?"}
		if status == demoTestMode {
			os.Args = []string{"rag", "--demo"}
		}
		if _, ok := timeoutStages[status]; ok {
			os.Exit(runCLI(100 * time.Millisecond))
		}
		main()
	}

	for _, status := range []int{http.StatusOK, http.StatusNoContent, http.StatusUnauthorized, http.StatusServiceUnavailable, chatFailureTestMode, demoTestMode, documentTimeoutTestMode, queryTimeoutTestMode, chatTimeoutTestMode} {
		t.Run(strconv.Itoa(status), func(t *testing.T) {
			dir := t.TempDir()
			if err := os.WriteFile(filepath.Join(dir, "notes.txt"), []byte("A passage for the search results."), 0o600); err != nil {
				t.Fatal(err)
			}
			var stdout, stderr bytes.Buffer
			ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
			defer cancel()
			cmd := exec.CommandContext(ctx, os.Args[0], "-test.run=^TestQueryEmbeddingCLI$")
			cmd.Dir = dir
			cmd.Env = append(os.Environ(),
				"RAG_TEST_QUERY_STATUS="+strconv.Itoa(status),
				"OPENAI_API_KEY="+queryTestCredential,
				"OPENAI_API_BASE_URL=https://user:"+queryTestCredential+"@example.invalid/v1",
				"OPENAI_MODEL=test-chat",
				"OPENAI_EMBEDDING_MODEL=test-embedding",
			)
			cmd.Stdout = &stdout
			var err error
			if status == http.StatusOK {
				runWithProgressChecks(t, cmd, &stderr)
			} else {
				cmd.Stderr = &stderr
				err = cmd.Run()
			}
			if strings.Contains(stdout.String()+stderr.String(), queryTestCredential) {
				t.Fatal("CLI output exposed a credential")
			}
			if strings.Contains(stdout.String(), "--- Query:") {
				t.Errorf("stdout echoed the query heading: %q", stdout.String())
			}
			if status == http.StatusNoContent || status == demoTestMode {
				if strings.Contains(stderr.String(), "Generating answer...") {
					t.Errorf("unexpected answer generation progress: %s", &stderr)
				}
			}
			if status == demoTestMode {
				if err != nil {
					t.Fatalf("demo failed: %v\nstderr: %s", err, &stderr)
				}
				return
			}
			if status == http.StatusNoContent {
				if err != nil || !strings.Contains(stdout.String(), "No passages matched") ||
					strings.Contains(stdout.String(), "Sources:") || strings.Contains(stdout.String(), "Answer:") {
					t.Fatalf("expected only no-match guidance, got %v\nstdout: %s\nstderr: %s", err, &stdout, &stderr)
				}
				return
			}
			if status == http.StatusOK {
				const storeLine = "Using JSON Store"
				if strings.Contains(stdout.String(), storeLine) || !strings.Contains(stderr.String(), storeLine+"\n") {
					t.Fatalf("expected store selection only on stderr\nstdout: %s\nstderr: %s", &stdout, &stderr)
				}
				if strings.Contains(stderr.String(), "Stub answer") ||
					strings.Contains(stdout.String(), "Preparing document...") ||
					strings.Contains(stdout.String(), "Generating answer...") {
					t.Fatalf("answer or progress written to the wrong stream\nstdout: %s\nstderr: %s", &stdout, &stderr)
				}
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
			if stage, ok := timeoutStages[status]; ok {
				for _, want := range []string{stage + " timed out", "retry the same command"} {
					if !strings.Contains(stderr.String(), want) {
						t.Errorf("stderr should contain %q, got %q", want, stderr.String())
					}
				}
				if status != chatTimeoutTestMode {
					return
				}
			}
			if status == chatFailureTestMode || status == chatTimeoutTestMode {
				if status == chatFailureTestMode && !strings.Contains(stderr.String(), "Answer generation failed") {
					t.Errorf("expected an answer-generation error, got %q", stderr.String())
				}
				for _, want := range []string{"--- Search Results ---", "A passage for the search results."} {
					if !strings.Contains(stdout.String(), want) {
						t.Errorf("stdout should contain %q, got %q", want, stdout.String())
					}
				}
				return
			}
			if stdout.Len() != 0 {
				t.Errorf("expected empty stdout after query embedding failed, got %q", stdout.String())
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

func runWithProgressChecks(t *testing.T, cmd *exec.Cmd, stderr *bytes.Buffer) {
	t.Helper()
	release, err := cmd.StdinPipe()
	if err != nil {
		t.Fatal(err)
	}
	progress, err := cmd.StderrPipe()
	if err != nil {
		t.Fatal(err)
	}
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}

	// The fake transport waits for one byte before returning from each stage.
	pending := []string{"Preparing document...", "Generating answer..."}
	lines := bufio.NewScanner(progress)
	for lines.Scan() {
		line := lines.Text()
		fmt.Fprintln(stderr, line)
		if len(pending) > 0 && line == pending[0] {
			if _, err := io.WriteString(release, " "); err != nil {
				t.Error(err)
			}
			pending = pending[1:]
		}
	}
	if err := cmd.Wait(); err != nil || lines.Err() != nil || len(pending) > 0 {
		t.Fatalf("process: %v, stderr read: %v, missing progress: %q\nstderr: %s", err, lines.Err(), pending, stderr)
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
		if (s.embeddings == 1 && s.queryStatus == documentTimeoutTestMode) ||
			(s.embeddings == 2 && s.queryStatus == queryTimeoutTestMode) {
			<-req.Context().Done()
			return nil, req.Context().Err()
		}
		if s.queryStatus == http.StatusOK && s.embeddings == 1 {
			if _, err := io.ReadFull(os.Stdin, make([]byte, 1)); err != nil {
				return nil, err
			}
		}
		body = `{"data":[{"embedding":[1,0]}]}`
		if s.embeddings == 2 {
			switch s.queryStatus {
			case http.StatusOK, chatFailureTestMode, chatTimeoutTestMode:
			case http.StatusNoContent:
				body = `{"data":[{"embedding":[0,1]}]}`
			default:
				status = s.queryStatus
				body = fmt.Sprintf(`{"error":{"message":%q}}`, "Rejected credential "+queryTestCredential)
			}
		}
	case "/v1/chat/completions":
		if s.queryStatus == chatTimeoutTestMode {
			<-req.Context().Done()
			return nil, req.Context().Err()
		}
		if s.queryStatus == http.StatusOK {
			if _, err := io.ReadFull(os.Stdin, make([]byte, 1)); err != nil {
				return nil, err
			}
		}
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
