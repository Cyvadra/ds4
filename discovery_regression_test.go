package ds4

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"reflect"
	"sync/atomic"
	"testing"
)

func TestDiscoveryRegressionCanonicalCandidates(t *testing.T) {
	var got []string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/models" {
			fmt.Fprint(w, `{"data":[{"id":"z-good","name":"A display","aliases":["a-alias"]},{"id":"b-bad","model":"a-other"}]}`)
			return
		}
		if r.URL.Path != "/v1/messages" {
			http.NotFound(w, r)
			return
		}
		var body struct {
			Model string `json:"model"`
		}
		json.NewDecoder(r.Body).Decode(&body)
		got = append(got, body.Model)
		if body.Model == "z-good" {
			fmt.Fprint(w, `{"type":"message"}`)
			return
		}
		w.WriteHeader(404)
		fmt.Fprint(w, `{"error":{"message":"model not found"}}`)
	}))
	defer server.Close()
	c := New("").WithBaseURL(server.URL)
	if err := c.Ping(); err != nil {
		t.Fatal(err)
	}
	if c.backendFor(backendOfficial).protocol != ProtocolAnthropic {
		t.Fatal("canonical fallback did not discover Anthropic")
	}
	if !reflect.DeepEqual(got, []string{"b-bad", "z-good"}) {
		t.Fatalf("probe models = %v", got)
	}
	if _, ok := c.officialModels["a-alias"]; !ok {
		t.Fatal("alias missing from routing")
	}
}

func TestDiscoveryRegressionStaticOrder(t *testing.T) {
	var got []string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Model string `json:"model"`
		}
		json.NewDecoder(r.Body).Decode(&body)
		got = append(got, body.Model)
		if body.Model == "a-second" {
			fmt.Fprint(w, `{"type":"message"}`)
			return
		}
		w.WriteHeader(400)
		fmt.Fprint(w, `{"error":{"message":"unsupported model"}}`)
	}))
	defer server.Close()
	c := New("").WithAnthropicURL(server.URL).WithAnthropicModels("z-first", "a-second").WithOfficialProtocol(ProtocolChat)
	results := c.probeProviders(context.Background(), [3][]string{backendAnthropic: {"z-first", "a-second"}}, false)
	if results[backendAnthropic].protocol != ProtocolAnthropic || !reflect.DeepEqual(got, []string{"z-first", "a-second"}) {
		t.Fatalf("results=%v models=%v", results, got)
	}
}

func TestDiscoveryRegressionInconclusivePreservesAndRetries(t *testing.T) {
	for _, tc := range []struct {
		name   string
		status int
		body   string
	}{
		{"auth", 401, `unauthorized`}, {"forbidden", 403, `forbidden`}, {"rate", 429, `limited`}, {"server", 503, `unavailable`}, {"not-implemented", 501, `unavailable`}, {"malformed", 200, `{`}, {"wrong-shape", 200, `{"choices":[]}`}, {"model", 404, `{"error":{"message":"model not found"}}`}, {"validation", 400, `invalid request`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var phase atomic.Int32
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path == "/models" {
					fmt.Fprint(w, `{"data":[{"id":"m"}]}`)
					return
				}
				if r.URL.Path == "/v1/messages" {
					if phase.Load() == 1 {
						w.WriteHeader(tc.status)
						fmt.Fprint(w, tc.body)
					} else {
						fmt.Fprint(w, `{"type":"message"}`)
					}
					return
				}
				http.NotFound(w, r)
			}))
			defer server.Close()
			c := New("").WithBaseURL(server.URL)
			if err := c.Ping(); err != nil {
				t.Fatal(err)
			}
			phase.Store(1)
			if err := c.Ping(); err != nil {
				t.Fatal(err)
			}
			if choice := c.detected[backendOfficial]; choice.protocol != ProtocolAnthropic || choice.probed {
				t.Fatalf("lost prior choice or cached uncertainty: %+v", choice)
			}
			phase.Store(2)
			c.refreshModels(context.Background(), true, false)
			if !c.detected[backendOfficial].probed {
				t.Fatal("later refresh did not retry")
			}
		})
	}
}

type discoveryRegressionTransport func(*http.Request) (*http.Response, error)

func (f discoveryRegressionTransport) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func TestDiscoveryRegressionTransportPreservesChoice(t *testing.T) {
	c := New("").WithHTTPClient(&http.Client{Transport: discoveryRegressionTransport(func(*http.Request) (*http.Response, error) {
		return nil, errors.New("offline")
	})})
	c.detected[backendOfficial] = protocolChoice{protocol: ProtocolResponses, path: "/v1/responses", probed: true}
	results := c.probeProviders(context.Background(), [3][]string{backendOfficial: {"m"}}, true)
	if choice := results[backendOfficial]; choice.protocol != ProtocolResponses || choice.path != "/v1/responses" || choice.probed {
		t.Fatalf("transport failure changed previous route or cached uncertainty: %+v", choice)
	}
}

func TestDiscoveryRegressionDefinitiveChatCached(t *testing.T) {
	var posts atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/models" {
			fmt.Fprint(w, `{"data":[{"id":"m"}]}`)
			return
		}
		posts.Add(1)
		http.NotFound(w, r)
	}))
	defer server.Close()
	c := New("").WithBaseURL(server.URL)
	c.Ping()
	c.refreshModels(context.Background(), true, false)
	if choice := c.detected[backendOfficial]; choice.protocol != ProtocolChat || !choice.probed {
		t.Fatalf("choice=%+v", choice)
	}
	if posts.Load() != 4 {
		t.Fatalf("cached Chat reprobed: %d", posts.Load())
	}
}
