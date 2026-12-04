package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"io/fs"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/sashabaranov/go-openai"
	"github.com/tik-choco-lab/rag/internal/config"
	"github.com/tik-choco-lab/rag/pkg/content"
	"github.com/tik-choco-lab/rag/pkg/llm"
	"github.com/tik-choco-lab/rag/pkg/store"
)

const (
	configPath     = "config.json"
	dbPath         = "store.json"
	tableName      = "documents"
	displayLen     = 20
	searchSliceLen = 50
)

func main() {
	os.Exit(runCLI(2 * time.Minute))
}

func runCLI(timeout time.Duration) int {
	opts, err := parseArgs(filepath.Base(os.Args[0]), os.Args[1:], os.Stderr)
	if err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		return 2
	}

	if opts.Demo {
		printDemo(os.Stdout)
		return 0
	}

	rawText, err := readDocument(opts.File)
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		return 1
	}

	metadata, err := documentMetadata(opts.File)
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		return 1
	}

	cfg, err := config.LoadConfig(configPath)
	if err != nil {
		fmt.Fprintln(os.Stderr, missingConfigMessage(configPath, err))
		return 1
	}

	storeType, err := normalizeStoreType(cfg.StoreType)
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		return 1
	}

	if cfg.API.APIKey == "" {
		fmt.Fprintln(os.Stderr, missingAPIKeyMessage())
		if _, statErr := os.Stat(configPath); errors.Is(statErr, fs.ErrNotExist) {
			fmt.Fprintln(os.Stderr)
			fmt.Fprintln(os.Stderr, missingConfigMessage(configPath, statErr))
		}
		return 1
	}

	client := llm.NewOpenAIClient(llm.Config{
		APIKey:         cfg.API.APIKey,
		BaseURL:        cfg.API.BaseURL,
		Model:          cfg.API.Model,
		EmbeddingModel: cfg.API.EmbeddingModel,
	})

	var dataStore store.Store
	if storeType == "postgres" {
		var err error
		dataStore, err = store.NewPostgresStore(buildPostgresDSN(cfg.Postgres), tableName)
		if err != nil {
			fmt.Fprintf(os.Stderr, "Error: %s\n", postgresInitErrorMessage(cfg.Postgres, err))
			return 1
		}
		fmt.Fprintln(os.Stderr, "Using Postgres Store")
	} else {
		dataStore = store.NewJSONStore(dbPath)
		fmt.Fprintln(os.Stderr, "Using JSON Store")
	}
	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	defer cancel()

	fmt.Fprintln(os.Stderr, "Preparing document...")
	err = dataStore.AddDocument(ctx, opts.File, rawText, metadata, cfg.Chunk.Size, cfg.Chunk.Overlap, client.CreateEmbeddings)
	if err != nil {
		if !printStageTimeout("Document preparation", err) {
			fmt.Fprintf(os.Stderr, "Error: Failed to add document: %v\n", err)
		}
		return 1
	}

	query := opts.Query
	fmt.Printf("\n--- Query: %s ---\n", query)

	queryEmbedding, err := client.CreateEmbedding(ctx, query)
	if err != nil {
		if !printStageTimeout("Query embedding", err) {
			fmt.Fprintf(os.Stderr, "Error: %s\n", queryEmbeddingErrorMessage(err))
		}
		return 1
	}

	searchOpts := store.SearchOptions{
		TopK:          cfg.Retrieval.TopK,
		Threshold:     cfg.Retrieval.Threshold,
		MMRLambda:     cfg.Retrieval.MMRLambda,
		RecencyWeight: cfg.Retrieval.RecencyWeight,
		Metadata: map[string]string{
			"version": "v1.0",
		},
	}

	results, err := dataStore.RecencySearch(ctx, queryEmbedding, searchOpts)

	if err != nil {
		if !printStageTimeout("Search", err) {
			fmt.Fprintf(os.Stderr, "Error: Search failed: %v\n", err)
		}
		return 1
	}

	if !printSearchResults(os.Stdout, results) {
		return 0
	}

	fmt.Fprintln(os.Stderr, "Generating answer...")
	answer, err := client.Chat(ctx, buildPrompt(results, query))
	if err != nil {
		const passagesHint = "You can still review the matched passages in Search Results."
		if printStageTimeout("Answer generation", err) {
			fmt.Fprintln(os.Stderr, passagesHint)
		} else {
			fmt.Fprintln(os.Stderr, "Error: Answer generation failed.", passagesHint)
		}
		return 1
	}

	printAnswer(os.Stdout, answer, results)
	return 0
}

func normalizeStoreType(value string) (string, error) {
	switch strings.ToLower(value) {
	case "", "json":
		return "json", nil
	case "postgres":
		return "postgres", nil
	default:
		return "", fmt.Errorf("unknown store_type %q. Allowed values are json and postgres (case-insensitive)", value)
	}
}

func printStageTimeout(stage string, err error) bool {
	if !errors.Is(err, context.DeadlineExceeded) {
		return false
	}
	fmt.Fprintf(os.Stderr, "Error: %s timed out. Wait briefly, then retry the same command.\n", stage)
	return true
}

func printAnswer(out io.Writer, answer string, results []content.SearchResult) {
	fmt.Fprintf(out, "\nAnswer:\n%s\n\nSources:\n", answer)
	for _, result := range results {
		excerpt := []rune(result.Text)
		if len(excerpt) > searchSliceLen {
			excerpt = append(excerpt[:searchSliceLen:searchSliceLen], '…')
		}
		fmt.Fprintf(out, "- %s: %s\n", result.DocID, string(excerpt))
	}
}

func queryEmbeddingErrorMessage(err error) string {
	// Provider errors can include credentials in response bodies or request URLs.
	message := "Query embedding failed"
	var apiErr *openai.APIError
	var requestErr *openai.RequestError
	var netErr net.Error
	var status int
	switch {
	case errors.As(err, &apiErr):
		status = apiErr.HTTPStatusCode
	case errors.As(err, &requestErr):
		status = requestErr.HTTPStatusCode
	}
	if status != 0 {
		message += fmt.Sprintf(" (HTTP %d)", status)
	}
	message += ".\nCheck that api.embedding_model is supported by the provider at api.base_url in config.json.\n" +
		"If set, OPENAI_EMBEDDING_MODEL and OPENAI_API_BASE_URL override those settings."

	switch status {
	case http.StatusRequestTimeout, http.StatusTooManyRequests, http.StatusInternalServerError,
		http.StatusBadGateway, http.StatusServiceUnavailable, http.StatusGatewayTimeout:
		message += "\nWait briefly, then retry the same command."
	default:
		if errors.As(err, &netErr) && netErr.Timeout() {
			message += "\nThe request timed out. Wait briefly, then retry the same command."
		}
	}
	return message
}

func printSearchResults(out io.Writer, results []content.SearchResult) bool {
	if len(results) == 0 {
		fmt.Fprintln(out, "\nNo passages matched your question. Try lowering retrieval.threshold or rephrasing your question.")
		return false
	}

	fmt.Fprintln(out, "\n--- Search Results ---")
	for _, res := range results {
		r := []rune(res.Text)
		l := searchSliceLen
		if len(r) < l {
			l = len(r)
		}
		fmt.Fprintf(out, "[Score: %.4f] %s...\n", res.Score, string(r[:l]))
	}
	return true
}

func missingAPIKeyMessage() string {
	return "Error: OpenAI API key is missing.\n" +
		"Set it in your shell with: export OPENAI_API_KEY=\"YOUR_API_KEY\"\n" +
		"Or set api.api_key in config.json. See config.example.json for the format."
}

// missingConfigMessage explains a config file problem and points to the
// example config shipped next to it. It covers a missing file and a file that
// is not valid JSON (reporting the line and column when they can be found).
func missingConfigMessage(path string, err error) string {
	example := filepath.Join(filepath.Dir(path), "config.example.json")
	copyCmd := fmt.Sprintf("cp %s %s", example, path)

	if errors.Is(err, fs.ErrNotExist) {
		return fmt.Sprintf("Error: Config file %s was not found.\n"+
			"Create it from the example with: %s\n"+
			"Then set api.api_key in it (or export OPENAI_API_KEY).", path, copyCmd)
	}

	var offset int64 = -1
	var syntaxErr *json.SyntaxError
	var typeErr *json.UnmarshalTypeError
	switch {
	case errors.As(err, &syntaxErr):
		offset = syntaxErr.Offset
	case errors.As(err, &typeErr):
		offset = typeErr.Offset
	}

	where := ""
	if offset > 0 {
		if data, readErr := os.ReadFile(path); readErr == nil {
			// The offset counts the offending byte itself; point at that byte.
			line, col := lineAndColumn(data, offset-1)
			where = fmt.Sprintf(" (line %d, column %d)", line, col)
		}
	}

	return fmt.Sprintf("Error: config file %s is not valid%s: %v\n"+
		"Fix it using %s as a reference, or start over with: %s", path, where, err, example, copyCmd)
}

// lineAndColumn returns the 1-based line and column of the byte at index offset.
func lineAndColumn(data []byte, offset int64) (int, int) {
	if offset < 0 {
		offset = 0
	}
	if offset > int64(len(data)) {
		offset = int64(len(data))
	}
	line, col := 1, 1
	for _, b := range data[:offset] {
		if b == '\n' {
			line++
			col = 1
		} else {
			col++
		}
	}
	return line, col
}

func documentMetadata(path string) (map[string]string, error) {
	info, err := os.Stat(path)
	if err != nil {
		return nil, fmt.Errorf("failed to read document modification time: %w", err)
	}
	return map[string]string{
		"version": "v1.0",
		"date":    info.ModTime().UTC().Format(time.RFC3339Nano),
	}, nil
}

// readDocument reads the document to index. When the file does not exist, the
// error names the absolute path that was checked and explains how to pass a
// different file. The original error stays wrapped for errors.Is checks.
func readDocument(path string) (string, error) {
	text, err := content.ReadTextFile(path)
	if err == nil {
		if strings.TrimSpace(text) == "" {
			return "", fmt.Errorf("Document %q is empty or contains only whitespace.", path)
		}
		return text, nil
	}
	if os.IsNotExist(err) {
		absPath, absErr := filepath.Abs(path)
		if absErr != nil {
			absPath = path
		}
		return "", fmt.Errorf("Failed to read file: %w\n"+
			"  Looked for the document at %s, but it does not exist.\n"+
			"  Run the command from the directory that contains %s, or pass the document explicitly with -f <path> (for example: -f notes.txt).",
			err, absPath, filepath.Base(path))
	}
	return "", fmt.Errorf("Failed to read file: %w", err)
}

func buildPrompt(results []content.SearchResult, query string) string {
	var contextText string
	for _, res := range results {
		contextText += res.Text + "\n---\n"
	}

	return fmt.Sprintf("以下の資料を参考に、質問に答えてください。\n\n# 資料\n%s\n\n# 質問\n%s", contextText, query)
}

// postgresInitErrorMessage explains a Postgres connection failure, points to the
// config keys to check, and mentions the JSON store fallback. The password is
// never included in the message.
func buildPostgresDSN(pg config.PostgresConfig) string {
	escape := strings.NewReplacer("\\", "\\\\", "'", "\\'")
	return fmt.Sprintf("host='%s' port='%d' user='%s' password='%s' dbname='%s' sslmode='%s'",
		escape.Replace(pg.Host), pg.Port, escape.Replace(pg.User), escape.Replace(pg.Password),
		escape.Replace(pg.DBName), escape.Replace(pg.SSLMode))
}

func postgresInitErrorMessage(pg config.PostgresConfig, err error) string {
	errText := err.Error()
	if pg.Password != "" {
		errText = strings.ReplaceAll(errText, pg.Password, "********")
	}

	return fmt.Sprintf("Failed to initialize postgres store: %s\n"+
		"  Tried host=%q port=%d user=%q dbname=%q sslmode=%q.\n"+
		"  Check postgres.host, postgres.port, postgres.user, postgres.password, postgres.dbname and postgres.sslmode in %s\n"+
		"  (or the POSTGRES_* environment variables, which override them), and make sure the server is running and has the pgvector extension.\n"+
		"  To continue without Postgres, remove \"store_type\" from %s or set it to \"json\" to use the local JSON store.",
		errText, pg.Host, pg.Port, pg.User, pg.DBName, pg.SSLMode, configPath, configPath)
}
