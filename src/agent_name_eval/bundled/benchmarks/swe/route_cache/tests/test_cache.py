"""Unit tests for TTLRouteCache."""

from route_cache.cache import TTLRouteCache


def test_basic_set_and_get_within_ttl() -> None:
    cache = TTLRouteCache(capacity=3, default_ttl_s=10.0)
    cache.set("/v1/health", 200, now=100.0)
    assert cache.get("/v1/health", now=105.0) == 200
    assert cache.get("/v1/missing", now=105.0) is None


def test_exact_ttl_boundary_is_expired() -> None:
    cache = TTLRouteCache(capacity=2, default_ttl_s=10.0)
    cache.set("/v1/users", ["u1"], now=50.0)
    # At now == 60.0 (50.0 + 10.0), entry has reached its TTL deadline and must expire.
    assert cache.get("/v1/users", now=60.0) is None


def test_updating_existing_key_at_capacity_does_not_evict() -> None:
    cache = TTLRouteCache(capacity=2, default_ttl_s=30.0)
    cache.set("route_a", "v1", now=10.0)
    cache.set("route_b", "v1", now=11.0)
    # Updating route_b in-place when len == capacity must NOT evict route_a!
    cache.set("route_b", "v2", now=12.0)
    assert cache.get("route_a", now=15.0) == "v1"
    assert cache.get("route_b", now=15.0) == "v2"
