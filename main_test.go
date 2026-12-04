package main

import (
	"errors"
	"strings"
	"testing"

	"github.com/tik-choco-lab/rag/internal/config"
)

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
