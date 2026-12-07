package ds4

import (
	"context"
	"crypto/tls"
	"crypto/x509"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"strings"
	"syscall"
	"testing"
	"time"
)

type retryTransportStep struct {
	err    error
	status int
	body   io.ReadCloser
}
type retryScriptTransport struct {
	t      *testing.T
	steps  []retryTransportStep
	calls  int
	accept string
}

func (s *retryScriptTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	s.t.Helper()
	if s.calls >= len(s.steps) {
		s.t.Fatalf("unexpected attempt %d", s.calls+1)
	}
	if req.Header.Get("Accept") != s.accept {
		s.t.Errorf("Accept = %q", req.Header.Get("Accept"))
	}
	data, err := io.ReadAll(req.Body)
	if err != nil || string(data) != `{"prompt":"hello"}` {
		s.t.Fatalf("replayed body = %q, %v", data, err)
	}
	step := s.steps[s.calls]
	s.calls++
	if step.err != nil {
		return nil, step.err
	}
	body := step.body
	if body == nil {
		body = io.NopCloser(strings.NewReader("ok"))
	}
	return &http.Response{StatusCode: step.status, Header: make(http.Header), Body: body, Request: req}, nil
}
func retryTransportCall(ctx context.Context, c *Client, stream bool) error {
	target := backend{baseURL: "http://retry.invalid"}
	body := map[string]string{"prompt": "hello"}
	if stream {
		r, err := c.doStreamRequest(ctx, target, http.MethodPost, "/test", body)
		if err != nil {
			return err
		}
		defer r.Close()
		_, err = io.ReadAll(r)
		return err
	}
	_, err := c.doRequest(ctx, target, http.MethodPost, "/test", body)
	return err
}
func TestTransportRetryBudget(t *testing.T) {
	for _, stream := range []bool{false, true} {
		for _, tc := range []struct {
			name    string
			budget  int
			steps   []retryTransportStep
			calls   int
			wantErr bool
		}{
			{"disabled", 0, []retryTransportStep{{err: syscall.ECONNRESET}}, 1, true},
			{"negative", -1, []retryTransportStep{{err: syscall.ECONNRESET}}, 1, true},
			{"recover", 1, []retryTransportStep{{err: syscall.ECONNRESET}, {status: 200}}, 2, false},
			{"exhausted", 1, []retryTransportStep{{err: syscall.EPIPE}, {err: syscall.ECONNREFUSED}}, 2, true},
			{"send then status", 1, []retryTransportStep{{err: syscall.ECONNRESET}, {status: 503}}, 2, true},
			{"status then send", 1, []retryTransportStep{{status: 429}, {err: syscall.EPIPE}}, 2, true},
			{"mixed recovery", 2, []retryTransportStep{{status: 500}, {err: syscall.ECONNRESET}, {status: 200}}, 3, false},
		} {
			t.Run(fmt.Sprintf("stream=%v/%s", stream, tc.name), func(t *testing.T) {
				s := &retryScriptTransport{t: t, steps: tc.steps, accept: "application/json"}
				if stream {
					s.accept = "text/event-stream"
				}
				c := New("test").WithHTTPClient(&http.Client{Transport: s}).WithRetry(tc.budget)
				err := retryTransportCall(context.Background(), c, stream)
				if (err != nil) != tc.wantErr || s.calls != tc.calls {
					t.Fatalf("calls=%d err=%v", s.calls, err)
				}
			})
		}
	}
}

type retryTimeoutError struct{}

func (retryTimeoutError) Error() string   { return "transport timeout" }
func (retryTimeoutError) Timeout() bool   { return true }
func (retryTimeoutError) Temporary() bool { return false }

func TestTransportRetryClassifier(t *testing.T) {
	for _, tc := range []struct {
		name string
		err  error
		want bool
	}{
		{"reset", syscall.ECONNRESET, true}, {"refused", syscall.ECONNREFUSED, true}, {"pipe", syscall.EPIPE, true},
		{"dns temporary", &net.DNSError{IsTemporary: true}, true}, {"dns timeout", &net.DNSError{IsTimeout: true}, true},
		{"transport timeout", retryTimeoutError{}, true},
		{"permanent dns", &net.DNSError{IsNotFound: true}, false},
		{"not found dominates timeout", &net.DNSError{IsNotFound: true, IsTimeout: true}, false},
		{"dns unknown", &net.DNSError{}, false},
		{"cancel", context.Canceled, false}, {"deadline", context.DeadlineExceeded, false},
		{"certificate", x509.UnknownAuthorityError{}, false}, {"tls", tls.RecordHeaderError{}, false},
		{"configuration", &url.Error{Op: "parse", URL: ":", Err: errors.New("invalid URL")}, false},
		{"eof", io.EOF, false}, {"unexpected eof", io.ErrUnexpectedEOF, false},
		{"unknown", errors.New("connection reset by peer"), false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			wrapped := fmt.Errorf("wrapped: %w", &url.Error{Op: "Post", URL: "http://retry.invalid", Err: tc.err})
			if got := isTransientSendError(context.Background(), wrapped); got != tc.want {
				t.Fatalf("got %v want %v", got, tc.want)
			}
			if !tc.want {
				for _, stream := range []bool{false, true} {
					s := &retryScriptTransport{t: t, steps: []retryTransportStep{{err: tc.err}}, accept: "application/json"}
					if stream {
						s.accept = "text/event-stream"
					}
					err := retryTransportCall(context.Background(), New("test").WithHTTPClient(&http.Client{Transport: s}).WithRetry(2), stream)
					if err == nil || s.calls != 1 {
						t.Fatalf("calls=%d err=%v", s.calls, err)
					}
				}
			}
		})
	}
}

type retryFailBody struct{ closed bool }

func (*retryFailBody) Read([]byte) (int, error) { return 0, syscall.ECONNRESET }
func (b *retryFailBody) Close() error           { b.closed = true; return nil }
func TestTransportRetryDoesNotRetryBody(t *testing.T) {
	for _, stream := range []bool{false, true} {
		t.Run(fmt.Sprint(stream), func(t *testing.T) {
			body := &retryFailBody{}
			s := &retryScriptTransport{t: t, steps: []retryTransportStep{{status: 200, body: body}}, accept: "application/json"}
			if stream {
				s.accept = "text/event-stream"
			}
			err := retryTransportCall(context.Background(), New("test").WithHTTPClient(&http.Client{Transport: s}).WithRetry(3), stream)
			if !errors.Is(err, syscall.ECONNRESET) || s.calls != 1 || !body.closed {
				t.Fatalf("calls=%d closed=%v err=%v", s.calls, body.closed, err)
			}
		})
	}
}
func TestTransportRetryContext(t *testing.T) {
	for _, stream := range []bool{false, true} {
		for _, expired := range []bool{false, true} {
			t.Run(fmt.Sprintf("stream=%v/expired=%v", stream, expired), func(t *testing.T) {
				var ctx context.Context
				var cancel context.CancelFunc
				if expired {
					ctx, cancel = context.WithDeadline(context.Background(), time.Now().Add(-time.Second))
				} else {
					ctx, cancel = context.WithCancel(context.Background())
					cancel()
				}
				defer cancel()
				if isTransientSendError(ctx, syscall.ECONNRESET) {
					t.Fatal("dead context classified as retryable")
				}
				s := &retryScriptTransport{t: t, steps: []retryTransportStep{{err: syscall.ECONNRESET}}, accept: "application/json"}
				if stream {
					s.accept = "text/event-stream"
				}
				if err := retryTransportCall(ctx, New("test").WithHTTPClient(&http.Client{Transport: s}).WithRetry(3), stream); err == nil || s.calls != 1 {
					t.Fatalf("calls=%d err=%v", s.calls, err)
				}
			})
		}
	}
}

type retryCancelTransport struct {
	cancel context.CancelFunc
	calls  int
}

func (s *retryCancelTransport) RoundTrip(*http.Request) (*http.Response, error) {
	s.calls++
	s.cancel()
	return nil, syscall.ECONNRESET
}
func TestTransportRetryCanceledDuringSend(t *testing.T) {
	for _, stream := range []bool{false, true} {
		ctx, cancel := context.WithCancel(context.Background())
		s := &retryCancelTransport{cancel: cancel}
		err := retryTransportCall(ctx, New("test").WithHTTPClient(&http.Client{Transport: s}).WithRetry(3), stream)
		cancel()
		if err == nil || s.calls != 1 {
			t.Fatalf("calls=%d err=%v", s.calls, err)
		}
	}
}
