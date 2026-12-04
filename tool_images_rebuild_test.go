package ds4_test

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/Cyvadra/ds4"
)

func TestToolImages_RebuildKeepsExistingImages(t *testing.T) {
	client := ds4.New("k")
	first, err := client.Chat().User("q").
		ToolResultWithImages("c1", "shot", ds4.ImageURL("https://example.com/a.png")).Build()
	if err != nil {
		t.Fatal(err)
	}
	built := first.Messages[len(first.Messages)-1]
	extended := built.WithImages(ds4.ImageURL("https://example.com/b.png"))

	for round := 0; round < 2; round++ { // repeated builds must agree
		req, err := client.Chat().WithMessages(append(append([]ds4.Message(nil), first.Messages[:len(first.Messages)-1]...), extended)).Build()
		if err != nil {
			t.Fatal(err)
		}
		data, _ := json.Marshal(req.Messages[len(req.Messages)-1])
		text := string(data)
		a, b := strings.Index(text, "a.png"), strings.Index(text, "b.png")
		if a < 0 || b < 0 || a > b {
			t.Fatalf("round %d: want a.png then b.png, got %s", round, text)
		}
	}
	// The originally built message is not mutated by the extension.
	data, _ := json.Marshal(built)
	if strings.Contains(string(data), "b.png") {
		t.Fatalf("original message mutated: %s", data)
	}
}
