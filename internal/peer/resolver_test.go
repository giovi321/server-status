package peer

import (
	"context"
	"fmt"
	"io"
	"net"
	"reflect"
	"strings"
	"testing"
	"time"
)

func TestResolverDialsConfiguredServersInOrder(t *testing.T) {
	var tried []string
	dial := func(ctx context.Context, network, addr string) (net.Conn, error) {
		tried = append(tried, addr)
		if addr == "192.0.2.53:53" {
			return nil, fmt.Errorf("unreachable")
		}
		c, _ := net.Pipe()
		return c, nil
	}
	conn, err := dialFirst(context.Background(), "udp", []string{"192.0.2.53:53", "198.51.100.53:53"}, dial)
	if err != nil {
		t.Fatal(err)
	}
	conn.Close()
	if want := []string{"192.0.2.53:53", "198.51.100.53:53"}; !reflect.DeepEqual(tried, want) {
		t.Fatalf("tried %v", tried)
	}
}

func TestDialFirstAllFail(t *testing.T) {
	dial := func(ctx context.Context, network, addr string) (net.Conn, error) { return nil, fmt.Errorf("no") }
	if _, err := dialFirst(context.Background(), "udp", []string{"192.0.2.53:53"}, dial); err == nil {
		t.Fatal("want error")
	}
}

func TestNewResolverEmptyIsNil(t *testing.T) {
	if NewResolver(nil) != nil || NewResolver([]string{}) != nil {
		t.Fatal("want nil")
	}
	if r := NewResolver([]string{"192.0.2.53:53"}); r == nil || !r.PreferGo {
		t.Fatal("want go resolver")
	}
}

// dnsReply builds the reply to one query: an A record for A queries, an empty
// NOERROR for others. It returns nil for a malformed query.
func dnsReply(buf []byte) []byte {
	n := len(buf)
	if n < 17 {
		return nil
	}
	// header, then one question: name labels, zero, qtype, qclass
	end := 12
	for end < n && buf[end] != 0 {
		end += int(buf[end]) + 1
	}
	end += 5
	if end > n {
		return nil
	}
	qtype := uint16(buf[end-4])<<8 | uint16(buf[end-3])
	resp := append([]byte(nil), buf[:end]...)
	resp[2], resp[3] = 0x81, 0x80 // response, recursion desired and available
	for i := 6; i < 12; i++ {
		resp[i] = 0
	}
	if qtype == 1 {
		resp[7] = 1
		resp = append(resp, 0xC0, 0x0C, 0, 1, 0, 1, 0, 0, 0, 60, 0, 4, 192, 0, 2, 7)
	}
	return resp
}

// fakeDNS listens on one loopback port over UDP and TCP (the Go resolver uses
// TCP when the host's resolv.conf says use-vc). With answer set it replies to
// every query; otherwise it reads and stays silent.
func fakeDNS(t *testing.T, answer bool) string {
	t.Helper()
	var ln net.Listener
	var pc net.PacketConn
	for i := 0; i < 20 && pc == nil; i++ {
		l, err := net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			t.Fatal(err)
		}
		p, err := net.ListenPacket("udp", l.Addr().String())
		if err != nil {
			l.Close()
			continue
		}
		ln, pc = l, p
	}
	if pc == nil {
		t.Fatal("no free port for both UDP and TCP")
	}
	t.Cleanup(func() { pc.Close(); ln.Close() })
	go func() {
		buf := make([]byte, 512)
		for {
			n, from, err := pc.ReadFrom(buf)
			if err != nil {
				return
			}
			if resp := dnsReply(buf[:n]); answer && resp != nil {
				pc.WriteTo(resp, from)
			}
		}
	}()
	go func() {
		for {
			c, err := ln.Accept()
			if err != nil {
				return
			}
			go func() {
				defer c.Close()
				for {
					var l [2]byte
					if _, err := io.ReadFull(c, l[:]); err != nil {
						return
					}
					q := make([]byte, int(l[0])<<8|int(l[1]))
					if _, err := io.ReadFull(c, q); err != nil {
						return
					}
					if resp := dnsReply(q); answer && resp != nil {
						c.Write(append([]byte{byte(len(resp) >> 8), byte(len(resp))}, resp...))
					}
				}
			}()
		}
	}()
	return ln.Addr().String()
}

func TestResolverSkipsSilentFirstServer(t *testing.T) {
	dead, live := fakeDNS(t, false), fakeDNS(t, true)
	r := NewResolver([]string{dead, live})
	ctx, cancel := context.WithTimeout(context.Background(), ProbeTimeout)
	defer cancel()
	start := time.Now()
	addrs, err := r.LookupHost(ctx, "host1.example.org")
	if err != nil {
		t.Fatalf("lookup after %v: %v", time.Since(start), err)
	}
	if len(addrs) != 1 || addrs[0] != "192.0.2.7" {
		t.Fatalf("addrs %v", addrs)
	}
	if d := time.Since(start); d >= ProbeTimeout {
		t.Fatalf("took %v", d)
	}
}

func TestResolverUDPConnIsPacketConn(t *testing.T) {
	r := NewResolver([]string{fakeDNS(t, true)})
	c, err := r.Dial(context.Background(), "udp", "ignored:53")
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	if _, ok := c.(net.PacketConn); !ok {
		t.Fatalf("%T is not a net.PacketConn", c)
	}
	c2, err := r.Dial(context.Background(), "tcp", "ignored:53")
	if err != nil {
		t.Fatal(err)
	}
	defer c2.Close()
	if _, ok := c2.(net.PacketConn); ok {
		t.Fatalf("tcp conn %T must not be a net.PacketConn", c2)
	}
}

// dnsQuery builds an unframed (UDP) A query.
func dnsQuery(name string) []byte {
	q := []byte{0, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0}
	for _, l := range strings.Split(name, ".") {
		q = append(q, byte(len(l)))
		q = append(q, l...)
	}
	return append(q, 0, 0, 1, 0, 1)
}

func TestResolverUDPExchangeSkipsSilentServer(t *testing.T) {
	dead, live := fakeDNS(t, false), fakeDNS(t, true)
	r := NewResolver([]string{dead, live})
	start := time.Now()
	for attempt := 0; attempt < 2; attempt++ {
		c, err := r.Dial(context.Background(), "udp", "ignored:53")
		if err != nil {
			t.Fatal(err)
		}
		c.SetDeadline(time.Now().Add(ProbeTimeout))
		if _, err := c.Write(dnsQuery("host1.example.org")); err != nil {
			t.Fatal(err)
		}
		buf := make([]byte, 512)
		n, err := c.Read(buf)
		c.Close()
		if err != nil {
			if attempt == 0 {
				continue // the silent server; the budget cut it short
			}
			t.Fatalf("second attempt: %v", err)
		}
		if n < 12 || buf[0] != 0 || buf[1] != 1 || buf[7] != 1 {
			t.Fatalf("bad reply % x", buf[:n])
		}
		if d := time.Since(start); d >= ProbeTimeout {
			t.Fatalf("took %v", d)
		}
		return
	}
	t.Fatal("no answer")
}
