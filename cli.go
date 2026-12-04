package main

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"strings"
)

const (
	defaultQuery = "RAGのメリットは何ありますか？"
	defaultFile  = "sample.txt"
)

// cliOptions holds the values a user can set on the command line.
type cliOptions struct {
	Query string
	File  string
	Demo  bool
}

// parseArgs parses command-line arguments (without the program name).
// Short and long forms are accepted: -q/--query and -f/--file.
// It returns flag.ErrHelp when -h or --help is given; usage has then
// already been written to output.
func parseArgs(name string, args []string, output io.Writer) (cliOptions, error) {
	opts := cliOptions{}

	fs := flag.NewFlagSet(name, flag.ContinueOnError)
	// runCLI prints the returned flag error with the CLI error prefix.
	fs.SetOutput(io.Discard)

	const queryUsage = "question to ask about the document"
	const fileUsage = "path of the text document to index and search"
	fs.StringVar(&opts.Query, "q", defaultQuery, queryUsage+" (shorthand for -query)")
	fs.StringVar(&opts.Query, "query", defaultQuery, queryUsage)
	fs.StringVar(&opts.File, "f", defaultFile, fileUsage+" (shorthand for -file)")
	fs.StringVar(&opts.File, "file", defaultFile, fileUsage)
	fs.BoolVar(&opts.Demo, "demo", false, "show local retrieval with a bundled document and question")

	fs.Usage = func() {
		fmt.Fprintf(output, "Usage: %s [-q question] [-f file]\n\n", name)
		fmt.Fprintf(output, "Run the offline demo with %s --demo.\n\n", name)
		fmt.Fprintf(output, "Indexes a text document and answers a question about it.\n\n")
		fmt.Fprintf(output, "Example:\n  %s -f notes.txt -q \"What are the main points?\"\n\nOptions:\n", name)
		fs.SetOutput(output)
		fs.PrintDefaults()
		fs.SetOutput(io.Discard)
	}

	if err := fs.Parse(args); err != nil {
		return cliOptions{}, err
	}
	if fs.NArg() > 0 {
		fs.Usage()
		return cliOptions{}, fmt.Errorf("unexpected arguments: %s", strings.Join(fs.Args(), " "))
	}
	if opts.Demo {
		return opts, nil
	}
	if strings.TrimSpace(opts.Query) == "" {
		return cliOptions{}, errors.New("question must not be empty (use -q)")
	}
	if strings.TrimSpace(opts.File) == "" {
		return cliOptions{}, errors.New("file path must not be empty (use -f)")
	}
	return opts, nil
}
