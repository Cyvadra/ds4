package ds4

import (
	"context"
	"errors"
	"testing"
)

// Once the caller cancels, no further callback runs, including the local
// reasoning flush, and the context error is returned.
func TestStreamNoCallbackAfterCancel(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	state := streamDelivery{ctx: ctx}
	calls := 0
	cb := func() error { calls++; return nil }
	if err := state.call(cb); err != nil || calls != 1 {
		t.Fatalf("live call: calls=%d err=%v", calls, err)
	}
	cancel()
	if err := state.call(cb); !errors.Is(err, context.Canceled) || calls != 1 {
		t.Fatalf("after cancel: calls=%d err=%v", calls, err)
	}
	if err := state.result(ctx, ProtocolChat, false, nil); !errors.Is(err, context.Canceled) {
		t.Fatalf("result = %v", err)
	}
}

// A second message_delta without a stop reason keeps the earlier one.
func TestAnthropicStopReasonSurvivesLaterDelta(t *testing.T) {
	var acc ChatStreamAccumulator
	body := &reliabilityBody{parts: reliabilitySSE(reliabilityAnthStart, reliabilityAnthText,
		`{"type":"message_delta","delta":{"stop_reason":"max_tokens"}}`,
		`{"type":"message_delta","delta":{},"usage":{"output_tokens":9}}`,
		reliabilityAnthStop)}
	err, _ := reliabilityRun(reliabilityAdapter{name: "anthropic", protocol: ProtocolAnthropic}, body,
		func(c ChatStreamChunk) error { acc.Add(c); return nil })
	if err != nil || acc.FinishReason() != FinishReasonLength {
		t.Fatalf("finish=%q err=%v", acc.FinishReason(), err)
	}
}

// message_delta without message_stop is an interruption, and the stop reason
// is never published as a final chunk.
func TestAnthropicDeltaWithoutStopIsInterrupted(t *testing.T) {
	var acc ChatStreamAccumulator
	body := &reliabilityBody{parts: reliabilitySSE(reliabilityAnthStart, reliabilityAnthText, reliabilityAnthDelta)}
	err, _ := reliabilityRun(reliabilityAdapter{name: "anthropic", protocol: ProtocolAnthropic}, body,
		func(c ChatStreamChunk) error { acc.Add(c); return nil })
	var interrupted *StreamInterruptedError
	if !errors.As(err, &interrupted) || acc.FinishReason() != "" {
		t.Fatalf("finish=%q err=%v", acc.FinishReason(), err)
	}
}
