package ds4_test

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/Cyvadra/ds4"
)

func TestToolImages_Anthropic(t *testing.T) {
	server, bodies := anthropicServer(t, func(w http.ResponseWriter, _ map[string]any) {
		fmt.Fprint(w, anthropicTextResponse)
	})
	client := anthropicClient(emptyOfficialModelsServer(t), server)

	_, err := client.Chat().Model("claude-test").User("look").
		AddMessage(ds4.Message{Role: ds4.RoleAssistant, ToolCalls: []ds4.ToolCall{
			{ID: "t1", Type: "function", Function: ds4.FunctionCall{Name: "shot", Arguments: "{}"}},
			{ID: "t2", Type: "function", Function: ds4.FunctionCall{Name: "shot", Arguments: "{}"}},
		}}).
		ToolResultWithImages("t1", "Captured.", ds4.ImageURL("https://example.com/a.png"), ds4.ImageBase64([]byte("png"), "image/png")).
		ToolResultWithImages("t2", "", ds4.ImageURL("https://example.com/b.png")).
		Do()
	if err != nil {
		t.Fatal(err)
	}
	messages, _ := json.Marshal((*bodies)[0]["messages"])
	for _, fragment := range []string{
		`{"content":[{"text":"Captured.","type":"text"},{"source":{"type":"url","url":"https://example.com/a.png"},"type":"image"},` +
			`{"source":{"data":"cG5n","media_type":"image/png","type":"base64"},"type":"image"}],"tool_use_id":"t1","type":"tool_result"}`,
		`{"content":[{"source":{"type":"url","url":"https://example.com/b.png"},"type":"image"}],"tool_use_id":"t2","type":"tool_result"}`,
	} {
		if !strings.Contains(string(messages), fragment) {
			t.Errorf("messages %s missing %s", messages, fragment)
		}
	}
	if (*bodies)[0]["model"] != "claude-test" {
		t.Errorf("model must not be swapped to the vision model: %v", (*bodies)[0]["model"])
	}

	// Text-only results stay plain strings.
	if _, err := client.Chat().Model("claude-test").User("q").ToolResult("t1", "plain").Do(); err != nil {
		t.Fatal(err)
	}
	messages, _ = json.Marshal((*bodies)[1]["messages"])
	if !strings.Contains(string(messages), `"content":"plain"`) {
		t.Errorf("text-only tool result changed: %s", messages)
	}
}

func TestToolImages_Responses(t *testing.T) {
	ps := newProtocolServer(t, map[string]string{"/responses": probeResponsesReply})
	client := ds4.New("k").WithBaseURL(ps.URL)
	_, err := client.Chat().Model("m").User("q").
		ToolResultWithImages("call_1", "ok", ds4.ImageURL("https://example.com/a.png", ds4.ImageDetailOriginal), ds4.ImageBase64([]byte("png"), "image/png", ds4.ImageDetailLow)).
		Do()
	if err != nil {
		t.Fatal(err)
	}
	bodies := ps.bodies["/responses"]
	input, _ := json.Marshal(bodies[len(bodies)-1]["input"])
	want := `{"call_id":"call_1","output":[{"text":"ok","type":"input_text"},` +
		`{"detail":"high","image_url":"https://example.com/a.png","type":"input_image"},` +
		`{"detail":"low","image_url":"data:image/png;base64,cG5n","type":"input_image"}],"type":"function_call_output"}`
	if !strings.Contains(string(input), want) {
		t.Errorf("input %s missing %s", input, want)
	}
}

func TestToolImages_ChatCompletions(t *testing.T) {
	var body map[string]any
	server := httptest.NewServer(withOfficialModels(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewDecoder(r.Body).Decode(&body)
		fmt.Fprint(w, `{"choices":[{"message":{"role":"assistant","content":"ok"}}]}`)
	}))
	defer server.Close()
	client := ds4.New("k").WithBaseURL(server.URL)

	if _, err := client.Chat().User("q").ToolResultWithImages("c1", "", ds4.ImageURL("https://example.com/a.png")).Do(); err != nil {
		t.Fatal(err)
	}
	if body["model"] != ds4.ModelDeepSeekV4FlashVisionExp {
		t.Errorf("model = %v", body["model"])
	}
	messages, _ := body["messages"].([]any)
	tool, _ := json.Marshal(messages[len(messages)-1])
	want := `{"content":[{"image_url":{"url":"https://example.com/a.png"},"type":"image_url"}],"role":"tool","tool_call_id":"c1"}`
	if string(tool) != want {
		t.Errorf("tool message = %s, want %s", tool, want)
	}
}

func TestToolImages_Validation(t *testing.T) {
	client := ds4.New("k")
	tests := map[string]*ds4.ChatBuilder{
		"bad url":  client.Chat().User("q").ToolResultWithImages("c", "", ds4.ImageURL("ftp://x/a.png")),
		"bad mime": client.Chat().User("q").ToolResultWithImages("c", "", ds4.ImageBase64([]byte("x"), "image/bmp")),
		"empty":    client.Chat().User("q").ToolResultWithImages("c", "", ds4.ImageBase64(nil, "image/png")),
		"non-tool": client.Chat().AddMessage(ds4.Message{Role: ds4.RoleUser, Content: "x"}.WithImages(ds4.ImageURL("https://x/a.png"))),
		"too many": manyToolImages(client, 601),
	}
	for name, builder := range tests {
		if _, err := builder.Build(); err == nil {
			t.Errorf("%s: expected Build error", name)
		}
	}
	builder := client.Chat().User("q").ToolResultWithImages("c", "", ds4.ImageURL("https://x/a.png"))
	first, err := builder.Build()
	if err != nil {
		t.Fatal(err)
	}
	second, err := builder.Build()
	if err != nil {
		t.Fatal(err)
	}
	a, _ := json.Marshal(first.Messages)
	b, _ := json.Marshal(second.Messages)
	if string(a) != string(b) {
		t.Errorf("repeated Build differs:\n%s\n%s", a, b)
	}
}

func manyToolImages(client *ds4.Client, n int) *ds4.ChatBuilder {
	images := make([]ds4.Image, n)
	for i := range images {
		images[i] = ds4.ImageURL("https://example.com/a.png")
	}
	return client.Chat().User("q").ToolResultWithImages("c", "", images...)
}
