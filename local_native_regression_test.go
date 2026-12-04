package ds4_test

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/Cyvadra/ds4"
)

func TestLocalNativeReasoningPreserved(t *testing.T) {
	for _, protocol := range []ds4.Protocol{ds4.ProtocolAnthropic, ds4.ProtocolResponses} {
		t.Run(protocol.String(), func(t *testing.T) {
			var captured map[string]any
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path == "/models" {
					fmt.Fprint(w, `{"data":[{"id":"m"}]}`)
					return
				}
				if err := json.NewDecoder(r.Body).Decode(&captured); err != nil {
					t.Error(err)
				}
				if protocol == ds4.ProtocolAnthropic {
					fmt.Fprint(w, probeAnthropicReply)
				} else {
					fmt.Fprint(w, probeResponsesReply)
				}
			}))
			defer srv.Close()
			client := ds4.New("k").WithBaseURL(srv.URL).WithOfficialProtocol(ds4.ProtocolChat).WithLocalURL(srv.URL).WithLocalProtocol(protocol)
			if _, err := client.Chat().Model("m").User("q").ThinkingMode().ReasoningEffort(ds4.EffortLow).Do(); err != nil {
				t.Fatal(err)
			}
			if protocol == ds4.ProtocolAnthropic {
				if captured["thinking"] == nil || captured["output_config"] == nil {
					t.Fatalf("missing thinking controls: %#v", captured)
				}
			} else if captured["reasoning"] == nil {
				t.Fatalf("missing reasoning: %#v", captured)
			}
		})
	}
}

func TestResponsesThinkingOffAutomaticFallback(t *testing.T) {
	ps := newProtocolServer(t, map[string]string{"/responses": probeResponsesReply, "/chat/completions": `{"choices":[{"message":{"role":"assistant","content":"ok"}}]}`})
	client := ds4.New("k").WithBaseURL(ps.URL)
	if _, err := client.Chat().Model("m").User("q").Thinking(false).Do(); err != nil {
		t.Fatal(err)
	}
	if ps.count("/chat/completions|") != 1 {
		t.Fatal("disabled thinking did not fall back")
	}
}
