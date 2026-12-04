package main

import (
	"fmt"
	"io"
	"slices"
	"strings"
	"unicode"
)

const demoQuestion = "When does the library open on Saturdays?"

const demoDocument = `The library opens at 10 a.m. on Saturdays and closes at 4 p.m.

Visitors can return books using the drop box near the entrance.

Free Wi-Fi is available in the reading room.`

func printDemo(out io.Writer) {
	words := func(text string) []string {
		return strings.FieldsFunc(strings.ToLower(text), func(r rune) bool {
			return !unicode.IsLetter(r) && !unicode.IsNumber(r)
		})
	}

	questionWords := words(demoQuestion)
	bestPassage, bestScore := "", -1
	for _, passage := range strings.Split(demoDocument, "\n\n") {
		passageWords := words(passage)
		score := 0
		for _, word := range questionWords {
			if slices.Contains(passageWords, word) {
				score++
			}
		}
		if score > bestScore {
			bestPassage, bestScore = passage, score
		}
	}

	fmt.Fprintf(out, "Local retrieval demo\nQuestion: %s\nMatching passage: %s\n", demoQuestion, bestPassage)
}
