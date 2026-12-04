package ds4_test

import (
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/Cyvadra/ds4"
)

func TestFIMBearerAfterMessagesDetection(t *testing.T) {
	for _, local := range []bool{false, true} {
		for _, stream := range []bool{false, true} {
			t.Run(fmt.Sprintf("local=%v/stream=%v", local, stream), func(t *testing.T) {
				completions := 0
				srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					switch r.URL.Path {
					case "/models":
						fmt.Fprint(w, `{"data":[{"id":"m"}]}`)
					case "/v1/messages":
						fmt.Fprint(w, probeAnthropicReply)
					case "/completions", "/beta/completions":
						completions++
						if r.Header.Get("Authorization") != "Bearer k" || r.Header.Get("x-api-key") != "" {
							t.Errorf("completion auth = %q / %q", r.Header.Get("Authorization"), r.Header.Get("x-api-key"))
							http.Error(w, "auth", 401)
							return
						}
						if stream {
							fmt.Fprint(w, "data: {\"choices\":[{\"text\":\"ok\"}]}\n\ndata: [DONE]\n\n")
						} else {
							fmt.Fprint(w, `{"choices":[{"text":"ok"}]}`)
						}
					default:
						http.NotFound(w, r)
					}
				}))
				defer srv.Close()
				client := ds4.New("k").WithBaseURL(srv.URL)
				if local {
					client = ds4.New("unused").WithBaseURL(srv.URL).WithLocalURL(srv.URL).WithLocalKey("k").WithLocalFIM(true)
				}
				builder := client.FIM().Model("m").Prompt("x")
				if stream {
					if err := builder.Stream(func(ds4.FIMStreamChunk) error { return nil }); err != nil {
						t.Fatal(err)
					}
				} else {
					if _, err := builder.Do(); err != nil {
						t.Fatal(err)
					}
				}
				if completions != 1 {
					t.Fatalf("completion requests = %d", completions)
				}
			})
		}
	}
}

func TestNativeImageStillFallsBackToChat(t *testing.T) {
	ps := newProtocolServer(t, map[string]string{"/responses": probeResponsesReply, "/chat/completions": `{"choices":[{"message":{"role":"assistant","content":"ok"}}]}`})
	client := ds4.New("k").WithBaseURL(ps.URL)
	if _, err := client.Chat().Model("m").User("q").WithImageURL("https://example.com/a.png").Stop("END").Do(); err != nil {
		t.Fatal(err)
	}
	if ps.count("/chat/completions|") != 1 {
		t.Fatal("image request did not fall back to Chat")
	}
}

func TestReusedToolImagesEnforceFinalLimit(t *testing.T) {
	client := ds4.New("k")
	images := make([]ds4.Image, 600)
	for i := range images {
		images[i] = ds4.ImageURL("https://example.com/a.png")
	}
	first, err := client.Chat().User("q").ToolResultWithImages("c1", "", images...).Build()
	if err != nil {
		t.Fatal(err)
	}
	if _, err = client.Chat().WithMessages(first.Messages).Build(); err != nil {
		t.Fatalf("boundary: %v", err)
	}
	_, err = client.Chat().WithMessages(first.Messages).ToolResultWithImages("c2", "", ds4.ImageURL("https://example.com/b.png")).Build()
	if err == nil || !strings.Contains(err.Error(), "at most 600") {
		t.Fatalf("601 images: %v", err)
	}
}
