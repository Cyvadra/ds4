package ds4_test

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/Cyvadra/ds4"
)

const gatewayChatReply = `{"id":"c","object":"chat.completion","model":"z-chat","choices":[{"index":0,"message":{"role":"assistant","content":"chat-ok"},"finish_reason":"stop"}]}`

// mixedGateway advertises a-native (Messages only) and z-chat (Chat only).
func mixedGateway(t *testing.T) (*httptest.Server, func(string) int) {
	t.Helper()
	var mu sync.Mutex
	hits := map[string]int{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		data, _ := io.ReadAll(r.Body)
		var body struct {
			Model string `json:"model"`
		}
		_ = json.Unmarshal(data, &body)
		mu.Lock()
		hits[r.URL.Path+"|"+body.Model]++
		mu.Unlock()
		switch r.URL.Path {
		case "/models":
			fmt.Fprint(w, `{"data":[{"id":"a-native"},{"id":"z-chat"}]}`)
		case "/v1/messages":
			if body.Model == "z-chat" {
				w.WriteHeader(http.StatusBadRequest)
				fmt.Fprint(w, `{"error":{"message":"model unsupported on messages"}}`)
				return
			}
			fmt.Fprint(w, probeAnthropicReply)
		case "/chat/completions":
			fmt.Fprint(w, gatewayChatReply)
		default:
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(srv.Close)
	return srv, func(key string) int {
		mu.Lock()
		defer mu.Unlock()
		n := 0
		for k, v := range hits {
			if strings.HasPrefix(k, key) {
				n += v
			}
		}
		return n
	}
}

func TestModelProtocol_MixedGatewayRoutesEachModel(t *testing.T) {
	srv, count := mixedGateway(t)
	client := ds4.New("k").WithBaseURL(srv.URL)
	resp, err := client.Chat().Model("z-chat").User("q").Do()
	if err != nil || resp.Content() != "chat-ok" {
		t.Fatalf("chat-only model: %v %+v", err, resp)
	}
	resp, err = client.Chat().Model("a-native").User("q").Do()
	if err != nil || resp.Content() != "hi" {
		t.Fatalf("native model: %v %+v", err, resp)
	}
	// The verdict for z-chat is cached: a second request must not probe again.
	before := count("/v1/messages|z-chat")
	if _, err = client.Chat().Model("z-chat").User("q").Do(); err != nil {
		t.Fatal(err)
	}
	if after := count("/v1/messages|z-chat"); after != before {
		t.Errorf("z-chat re-probed: %d -> %d", before, after)
	}
}

func TestModelProtocol_PinBypassesModelProbe(t *testing.T) {
	srv, count := mixedGateway(t)
	client := ds4.New("k").WithBaseURL(srv.URL).WithOfficialProtocol(ds4.ProtocolChat)
	if _, err := client.Chat().Model("z-chat").User("q").Do(); err != nil {
		t.Fatal(err)
	}
	if n := count("/v1/messages"); n != 0 {
		t.Errorf("pinned provider probed Messages %d times", n)
	}
}
