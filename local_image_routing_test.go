package ds4_test

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/Cyvadra/ds4"
)

func TestLocalChatImagesRetainModelAndBackend(t *testing.T) {
	for _, stream := range []bool{false, true} {
		for _, source := range []string{"user", "tool", "rebuilt"} {
			t.Run(fmt.Sprintf("stream=%t/%s", stream, source), func(t *testing.T) {
				official := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					if r.URL.Path == "/models" {
						fmt.Fprint(w, `{"data":[{"id":"deepseek-v4-flash-vision-exp"}]}`)
						return
					}
					t.Errorf("image request reached official backend: %s", r.URL.Path)
					http.Error(w, "wrong backend", http.StatusBadRequest)
				}))
				defer official.Close()
				calls := 0
				local := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					if r.URL.Path == "/models" {
						fmt.Fprint(w, `{"data":[{"id":"local-vision"}]}`)
						return
					}
					calls++
					if r.URL.Path != "/chat/completions" {
						t.Errorf("path = %s", r.URL.Path)
					}
					if r.Header.Get("Authorization") != "Bearer local-key" {
						t.Errorf("wrong backend credentials")
					}
					var req map[string]any
					if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
						t.Error(err)
					}
					if req["model"] != "local-vision" {
						t.Errorf("model = %v", req["model"])
					}
					if req["thinking"] != nil || req["reasoning_effort"] != nil {
						t.Errorf("local thinking controls not stripped")
					}
					messages, _ := req["messages"].([]any)
					imageFound := false
					for _, raw := range messages {
						message := raw.(map[string]any)
						if parts, ok := message["content"].([]any); ok {
							for _, rawPart := range parts {
								if rawPart.(map[string]any)["type"] == "image_url" {
									imageFound = true
								}
							}
						}
					}
					if !imageFound {
						t.Error("missing image content part")
					}
					if stream {
						if req["stream"] != true {
							t.Error("missing stream flag")
						}
						w.Header().Set("Content-Type", "text/event-stream")
						fmt.Fprint(w, "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"}}]}\n\ndata: [DONE]\n\n")
					} else {
						fmt.Fprint(w, `{"choices":[{"message":{"role":"assistant","content":"ok"}}]}`)
					}
				}))
				defer local.Close()
				client := ds4.New("official-key").WithBaseURL(official.URL).WithOfficialProtocol(ds4.ProtocolChat).WithLocalURL(local.URL).WithLocalKey("local-key").WithLocalProtocol(ds4.ProtocolChat)
				builder := client.Chat().Model("local-vision").User("describe").ThinkingMode().ReasoningEffort(ds4.EffortLow)
				if source == "user" {
					builder.WithImageURL("https://example.com/image.png")
				} else {
					builder.ToolResultWithImages("call-1", "screenshot", ds4.ImageBase64([]byte("image"), "image/png"))
				}
				if source == "rebuilt" {
					req, err := builder.Build()
					if err != nil {
						t.Fatal(err)
					}
					builder.WithMessages(req.Messages)
				}
				var content string
				if stream {
					if err := builder.Stream(func(chunk ds4.ChatStreamChunk) error {
						for _, choice := range chunk.Choices {
							content += choice.Delta.Content
						}
						return nil
					}); err != nil {
						t.Fatal(err)
					}
				} else {
					resp, err := builder.Do()
					if err != nil {
						t.Fatal(err)
					}
					content = resp.Content()
				}
				if content != "ok" {
					t.Errorf("content = %q", content)
				}
				if calls != 1 {
					t.Errorf("local calls = %d", calls)
				}
			})
		}
	}
}
