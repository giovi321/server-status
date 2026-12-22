package peer

import (
	"context"
	"fmt"
	"net"
	"reflect"
	"testing"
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
