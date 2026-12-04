package store

import (
	"context"
	"path/filepath"
	"strings"
	"testing"
)

type countingEmbedder struct {
	calls  int
	chunks int
}

func (e *countingEmbedder) embed(_ context.Context, chunks []string) ([][]float32, error) {
	e.calls++
	e.chunks += len(chunks)
	out := make([][]float32, len(chunks))
	for i := range chunks {
		out[i] = []float32{1, 0, 0}
	}
	return out, nil
}

func countRecords(t *testing.T, s Store, docID string) int {
	t.Helper()
	js, ok := s.(*jsonStore)
	if !ok {
		t.Fatalf("expected *jsonStore, got %T", s)
	}
	n := 0
	for _, r := range js.records {
		if r.DocID == docID {
			n++
		}
	}
	return n
}

func TestJSONStoreAddDocumentTwiceDoesNotDuplicate(t *testing.T) {
	ctx := context.Background()
	path := filepath.Join(t.TempDir(), "store.json")
	text := strings.Repeat("Retrieval augmented generation sample text. ", 20)
	meta := map[string]string{"version": "v1.0"}
	const docID = "sample.txt"
	const chunkSize, overlap = 100, 20

	emb := &countingEmbedder{}

	s := NewJSONStore(path)
	if err := s.AddDocument(ctx, docID, text, meta, chunkSize, overlap, emb.embed); err != nil {
		t.Fatalf("first AddDocument: %v", err)
	}
	first := countRecords(t, s, docID)
	if first < 2 {
		t.Fatalf("expected multiple chunks, got %d", first)
	}
	if emb.calls != 1 {
		t.Fatalf("expected 1 embedding call after first ingest, got %d", emb.calls)
	}

	// Same process, same content: no new chunks, no embedding call.
	if err := s.AddDocument(ctx, docID, text, meta, chunkSize, overlap, emb.embed); err != nil {
		t.Fatalf("second AddDocument: %v", err)
	}
	if got := countRecords(t, s, docID); got != first {
		t.Fatalf("chunk count changed after re-ingest: got %d, want %d", got, first)
	}

	// New process (store reloaded from disk), same content: still deduplicated.
	reopened := NewJSONStore(path)
	if err := reopened.AddDocument(ctx, docID, text, meta, chunkSize, overlap, emb.embed); err != nil {
		t.Fatalf("AddDocument after reload: %v", err)
	}
	if got := countRecords(t, reopened, docID); got != first {
		t.Fatalf("chunk count changed after reload re-ingest: got %d, want %d", got, first)
	}
	if emb.calls != 1 {
		t.Fatalf("expected no re-embedding of unchanged content, got %d calls", emb.calls)
	}
}

func TestJSONStoreAddDocumentChangedContentReplacesChunks(t *testing.T) {
	ctx := context.Background()
	path := filepath.Join(t.TempDir(), "store.json")
	meta := map[string]string{"version": "v1.0"}
	const docID = "sample.txt"

	emb := &countingEmbedder{}
	s := NewJSONStore(path)

	if err := s.AddDocument(ctx, docID, strings.Repeat("a", 300), meta, 100, 0, emb.embed); err != nil {
		t.Fatalf("first AddDocument: %v", err)
	}
	if err := s.AddDocument(ctx, docID, strings.Repeat("b", 150), meta, 100, 0, emb.embed); err != nil {
		t.Fatalf("second AddDocument: %v", err)
	}
	if got := countRecords(t, s, docID); got != 2 {
		t.Fatalf("expected old chunks replaced by 2 new chunks, got %d", got)
	}
	if emb.calls != 2 {
		t.Fatalf("expected changed content to be re-embedded once, got %d calls", emb.calls)
	}
}
