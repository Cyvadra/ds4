package ds4

import (
	"errors"
	"net/http"
	"testing"
)

func TestStreamAPIErrorEnvelope(t *testing.T) {
	const envelope = `{"error":{"message":"quota","type":"insufficient_quota","param":"p","code":"429"}}`
	for _, name := range []string{"chat", "fim"} {
		for _, done := range []bool{false, true} {
			a := reliabilityAdapter{name: name, protocol: ProtocolChat}
			events := []string{reliabilityChatPartial, envelope}
			if name == "fim" {
				events[0] = reliabilityFIMPartial
			}
			if done {
				events = append(events, "[DONE]")
			}
			body := &reliabilityBody{parts: reliabilitySSE(events...)}
			calls := 0
			err, requests := reliabilityRun(a, body, func(ChatStreamChunk) error { calls++; return nil })
			var apiErr *APIError
			if !errors.As(err, &apiErr) {
				t.Fatalf("%s done=%v: want APIError, got %T %v", name, done, err, err)
			}
			if apiErr.StatusCode != http.StatusOK || apiErr.Message != "quota" || apiErr.Type != "insufficient_quota" || apiErr.Param != "p" || apiErr.Code != "429" {
				t.Fatalf("fields: %+v", apiErr)
			}
			if apiErr.IsRetryable() || requests != 1 {
				t.Fatalf("stream error must not retry: requests=%d", requests)
			}
			if calls != 1 {
				t.Fatalf("handler called for error event: calls=%d", calls)
			}
			if apiErr.Error() != "ds4: stream error: quota" {
				t.Fatalf("message: %q", apiErr.Error())
			}
		}
	}
}

func TestStreamErrorEnvelopeDetection(t *testing.T) {
	for in, want := range map[string]bool{
		`{"error":null}`:            false,
		`{"choices":[]}`:            false,
		`not json`:                  false,
		`{"error":{"message":"m"}}`: true,
		`{"error":"plain"}`:         true,
		`{"error":{"type":"t"}}`:    true,
	} {
		apiErr, ok := streamErrorEnvelope([]byte(in))
		if ok != want || (ok && apiErr.Message == "") {
			t.Fatalf("%s: ok=%v err=%+v", in, ok, apiErr)
		}
	}
}
