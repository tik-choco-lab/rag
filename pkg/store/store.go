package store

import (
	"context"
	"time"

	"github.com/tik-choco-lab/rag/pkg/content"
)

type SearchOptions struct {
	TopK          int
	Threshold     float32
	MMRLambda     float32
	RecencyWeight float32
	Metadata      map[string]string
}

type Store interface {
	AddDocument(ctx context.Context, docID string, text string, metadata map[string]string, chunkSize, overlap int, embeddingsFunc func(ctx context.Context, chunks []string) ([][]float32, error)) error
	Search(ctx context.Context, queryEmbedding []float32, options SearchOptions) ([]content.SearchResult, error)
	RecencySearch(ctx context.Context, queryEmbedding []float32, options SearchOptions) ([]content.SearchResult, error)
	DeleteDocument(ctx context.Context, docID string) error
}

// documentTime uses the file modification time when available. Older records
// can have a date-only label or no date and retain their original timestamp.
func documentTime(date string, createdAt time.Time) time.Time {
	modifiedAt, err := time.Parse(time.RFC3339Nano, date)
	if err != nil {
		return createdAt
	}
	return modifiedAt
}
