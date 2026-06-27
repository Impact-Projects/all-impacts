import time
from datetime import datetime, timezone

import pytest

from tests.common.infra.auth.jwt import JWTManager, JWTError
from tests.common.infra.auth.api_keys import APIKeyManager, APIKeyError, generate_api_key, hash_api_key
from tests.common.infra.auth.passwords import PasswordHasher, PasslibHasher
from tests.common.infra.auth.permissions import PermissionChecker, PermissionDeniedError, TeamPermissionResolver, Role, Action, PERMISSION_MATRIX
from tests.common.infra.auth.models import User, Team, TeamMembership, StoredAPIKey
from tests.common.infra.auth.rate_limit import RateLimiter, TokenBucket, SlidingWindowCounter, RateLimitRule, RateLimitManager


class TestJWT:
    def test_create_access_token(self):
        mgr = JWTManager(secret="test-secret-key")
        token = mgr.create_access_token("user123")
        assert isinstance(token, str)
        assert len(token) > 20

    def test_verify_token(self):
        mgr = JWTManager(secret="test-secret-key")
        token = mgr.create_access_token("user123")
        payload = mgr.verify(token)
        assert payload["sub"] == "user123"
        assert payload["type"] == "access"

    def test_verify_token_type(self):
        mgr = JWTManager(secret="secret")
        access = mgr.create_access_token("u1")
        refresh = mgr.create_refresh_token("u1")
        mgr.verify(access, expected_type="access")
        mgr.verify(refresh, expected_type="refresh")
        with pytest.raises(JWTError):
            mgr.verify(access, expected_type="refresh")

    def test_expired_token(self):
        mgr = JWTManager(secret="secret", access_token_ttl=-1)
        token = mgr.create_access_token("u1")
        with pytest.raises(JWTError):
            mgr.verify(token)

    def test_invalid_token(self):
        mgr = JWTManager(secret="secret")
        with pytest.raises(JWTError):
            mgr.verify("invalid.token.here")

    def test_refresh_token_flow(self):
        mgr = JWTManager(secret="secret", refresh_token_ttl=3600)
        refresh = mgr.create_refresh_token("user123")
        new_access, new_refresh = mgr.refresh_access_token(refresh)
        assert mgr.verify(new_access)["sub"] == "user123"
        assert mgr.verify(new_refresh)["sub"] == "user123"

    def test_decode_without_verify(self):
        mgr = JWTManager(secret="secret")
        token = mgr.create_access_token("u1")
        payload = mgr.decode(token, verify=False)
        assert payload["sub"] == "u1"

    def test_get_subject(self):
        mgr = JWTManager(secret="secret")
        token = mgr.create_access_token("user_x")
        assert mgr.get_subject(token) == "user_x"

    def test_is_expired(self):
        mgr = JWTManager(secret="secret", access_token_ttl=-1)
        token = mgr.create_access_token("u1")
        assert mgr.is_expired(token) is True

    def test_is_not_expired(self):
        mgr = JWTManager(secret="secret", access_token_ttl=3600)
        token = mgr.create_access_token("u1")
        assert mgr.is_expired(token) is False

    def test_extra_claims(self):
        mgr = JWTManager(secret="secret")
        token = mgr.create_access_token("u1", extra_claims={"role": "admin"})
        payload = mgr.verify(token)
        assert payload["role"] == "admin"


class TestAPIKeys:
    def test_generate_api_key(self):
        raw, key_hash, key_id = generate_api_key()
        assert raw.startswith("lmd_")
        assert len(key_hash) == 64
        assert len(key_id) > 10

    def test_hash_api_key(self):
        raw, _, _ = generate_api_key()
        h1 = hash_api_key(raw)
        h2 = hash_api_key(raw)
        assert h1 == h2

    def test_create_key(self):
        mgr = APIKeyManager()
        result = mgr.create_key("user1", "my-key")
        assert "raw_key" in result
        assert result["user_id"] == "user1"
        assert result["name"] == "my-key"
        assert result["is_active"] is True

    def test_get_key(self):
        mgr = APIKeyManager()
        result = mgr.create_key("user1", "k1")
        fetched = mgr.get_key(result["key_id"])
        assert fetched is not None
        assert fetched["name"] == "k1"

    def test_list_keys(self):
        mgr = APIKeyManager()
        mgr.create_key("u1", "k1")
        mgr.create_key("u1", "k2")
        mgr.create_key("u2", "k3")
        assert len(mgr.list_keys("u1")) == 2
        assert len(mgr.list_keys()) == 3

    def test_revoke_key(self):
        mgr = APIKeyManager()
        result = mgr.create_key("u1", "k1")
        assert mgr.revoke_key(result["key_id"]) is True
        assert mgr.get_key(result["key_id"])["is_active"] is False

    def test_revoke_nonexistent(self):
        mgr = APIKeyManager()
        assert mgr.revoke_key("nonexist") is False

    def test_rotate_key(self):
        mgr = APIKeyManager()
        result = mgr.create_key("u1", "k1")
        new = mgr.rotate_key(result["key_id"])
        assert new is not None
        assert mgr.get_key(result["key_id"])["is_active"] is False
        assert new["user_id"] == "u1"

    def test_validate_key(self):
        mgr = APIKeyManager()
        result = mgr.create_key("u1", "k1")
        validated = mgr.validate_key(result["raw_key"])
        assert validated is not None
        assert validated["name"] == "k1"

    def test_validate_revoked_key(self):
        mgr = APIKeyManager()
        result = mgr.create_key("u1", "k1")
        mgr.revoke_key(result["key_id"])
        with pytest.raises(APIKeyError):
            mgr.validate_key(result["raw_key"])

    def test_validate_nonexistent_key(self):
        mgr = APIKeyManager()
        with pytest.raises(APIKeyError):
            mgr.validate_key("lmd_fake_key_12345")

    def test_touch_key(self):
        mgr = APIKeyManager()
        result = mgr.create_key("u1", "k1")
        mgr.touch_key(result["key_id"])
        assert mgr.get_key(result["key_id"])["last_used_at"] is not None


class TestPasswords:
    def test_hash_and_verify(self):
        hasher = PasswordHasher(rounds=4)
        h = hasher.hash("my_password")
        assert hasher.verify("my_password", h) is True
        assert hasher.verify("wrong_password", h) is False

    def test_needs_rehash(self):
        hasher = PasswordHasher(rounds=4)
        h = hasher.hash("pwd")
        assert hasher.needs_rehash(h) is False

    def test_passlib_hasher_bcrypt(self):
        hasher = PasslibHasher("bcrypt")
        h = hasher.hash("test_pwd")
        assert hasher.verify("test_pwd", h) is True
        assert hasher.verify("wrong", h) is False

    def test_passlib_hasher_invalid_scheme(self):
        with pytest.raises(ValueError):
            PasslibHasher("md5")


class TestPermissions:
    def test_admin_has_all_permissions(self):
        checker = PermissionChecker()
        for action in Action:
            assert checker.check("admin", action.value) is True

    def test_editor_permissions(self):
        checker = PermissionChecker()
        assert checker.check("editor", "load_model") is True
        assert checker.check("editor", "run_inference") is True
        assert checker.check("editor", "start_training") is True
        assert checker.check("editor", "manage_team") is False
        assert checker.check("editor", "generate_api_keys") is True

    def test_viewer_permissions(self):
        checker = PermissionChecker()
        assert checker.check("viewer", "run_inference") is True
        assert checker.check("viewer", "run_benchmark") is True
        assert checker.check("viewer", "load_model") is False
        assert checker.check("viewer", "start_training") is False
        assert checker.check("viewer", "manage_team") is False

    def test_require_passes(self):
        checker = PermissionChecker()
        checker.require("admin", "manage_team")

    def test_require_fails(self):
        checker = PermissionChecker()
        with pytest.raises(PermissionDeniedError):
            checker.require("viewer", "manage_team")

    def test_get_allowed_actions(self):
        checker = PermissionChecker()
        actions = checker.get_allowed_actions("admin")
        assert len(actions) == len(Action)

    def test_get_highest_role(self):
        checker = PermissionChecker()
        assert checker.get_highest_role(["viewer", "admin", "editor"]) == "admin"
        assert checker.get_highest_role(["viewer"]) == "viewer"
        assert checker.get_highest_role([]) is None

    def test_require_at_least(self):
        checker = PermissionChecker()
        checker.require_at_least("admin", "editor")
        with pytest.raises(PermissionDeniedError):
            checker.require_at_least("viewer", "editor")

    def test_team_permission_resolver(self):
        resolver = TeamPermissionResolver()
        memberships = [
            {"user_id": "u1", "team_id": "t1", "role": "admin"},
            {"user_id": "u1", "team_id": "t2", "role": "viewer"},
        ]
        assert resolver.check_team_permission(memberships, "t1", "manage_team") is True
        assert resolver.check_team_permission(memberships, "t2", "manage_team") is False
        assert resolver.check_team_permission(memberships, "t3", "run_inference") is False

    def test_team_permission_require(self):
        resolver = TeamPermissionResolver()
        memberships = [{"user_id": "u1", "team_id": "t1", "role": "viewer"}]
        with pytest.raises(PermissionDeniedError):
            resolver.require_team_permission(memberships, "t1", "manage_team")


class TestModelsUser:
    def test_user_creation(self):
        u = User("test@example.com", "Test User", "hashed_pwd")
        assert u.email == "test@example.com"
        assert u.name == "Test User"
        assert u.id is not None
        assert u.teams == []
        assert u.api_key_ids == []

    def test_user_to_dict(self):
        u = User("a@b.com", "A", "hp")
        d = u.to_dict()
        assert d["email"] == "a@b.com"
        assert d["name"] == "A"
        assert "hashed_password" not in d

    def test_user_from_dict(self):
        d = {"email": "a@b.com", "name": "A", "hashed_password": "hp", "id": "uid1", "teams": [], "api_key_ids": []}
        u = User.from_dict(d)
        assert u.email == "a@b.com"
        assert u.id == "uid1"

    def test_team_creation(self):
        t = Team("My Team")
        assert t.name == "My Team"
        assert t.members == []

    def test_team_with_members(self):
        t = Team("Team")
        m = TeamMembership("u1", t.id, "admin")
        t.members.append(m)
        d = t.to_dict()
        assert len(d["members"]) == 1

    def test_team_membership(self):
        m = TeamMembership("u1", "t1", "admin")
        d = m.to_dict()
        assert d["role"] == "admin"
        restored = TeamMembership.from_dict(d)
        assert restored.role == "admin"

    def test_stored_api_key(self):
        k = StoredAPIKey(key_id="k1", user_id="u1", name="key1", key_hash="abcdef", key_prefix="lmd_")
        d = k.to_dict()
        assert d["key_prefix"] == "lmd_"
        restored = StoredAPIKey.from_dict(d)
        assert restored.name == "key1"


class TestRateLimit:
    def test_token_bucket_consume(self):
        bucket = TokenBucket(capacity=10, refill_rate=5)
        for _ in range(10):
            assert bucket.consume() is True
        assert bucket.consume() is False

    def test_token_bucket_refill(self):
        bucket = TokenBucket(capacity=10, refill_rate=100, refill_interval=0.01)
        bucket.consume(10)
        assert bucket.consume() is False
        time.sleep(0.02)
        assert bucket.consume() is True

    def test_token_bucket_available(self):
        bucket = TokenBucket(capacity=5, refill_rate=1)
        assert bucket.available == 5
        bucket.consume(3)
        assert bucket.available == 2

    def test_token_bucket_reset(self):
        bucket = TokenBucket(capacity=10, refill_rate=1)
        bucket.consume(10)
        bucket.reset()
        assert bucket.available == 10

    def test_token_bucket_invalid_capacity(self):
        with pytest.raises(ValueError):
            TokenBucket(capacity=0, refill_rate=1)

    def test_token_bucket_invalid_rate(self):
        with pytest.raises(ValueError):
            TokenBucket(capacity=10, refill_rate=0)

    def test_sliding_window(self):
        window = SlidingWindowCounter(max_requests=3, window_seconds=60)
        assert window.allow() is True
        assert window.allow() is True
        assert window.allow() is True
        assert window.allow() is False

    def test_sliding_window_count(self):
        window = SlidingWindowCounter(max_requests=10, window_seconds=60)
        window.allow()
        window.allow()
        assert window.count >= 2

    def test_rate_limiter_bucket(self, mocker):
        limiter = RateLimiter()
        assert limiter.check_bucket("user:1", capacity=5, refill_rate=1) is True

    def test_rate_limiter_window(self):
        limiter = RateLimiter()
        assert limiter.check_window("user:1") is True

    def test_rate_limiter_reset_bucket(self):
        limiter = RateLimiter()
        limiter.check_bucket("user:1", 5, 1)
        limiter.reset_bucket("user:1")

    def test_rate_limiter_reset_window(self):
        limiter = RateLimiter()
        limiter.check_window("user:1")
        limiter.reset_window("user:1")

    def test_rate_limiter_reset_all(self):
        limiter = RateLimiter()
        limiter.reset_all()

    def test_rate_limit_rule(self):
        rule = RateLimitRule(route="/api/infer", capacity=60, refill_rate=1, window_max=100)
        assert rule.route == "/api/infer"
        assert rule.capacity == 60

    def test_rate_limit_manager(self):
        mgr = RateLimitManager()
        rule = RateLimitRule("/api/infer", capacity=10, refill_rate=10, window_max=20)
        mgr.add_rule(rule)
        assert mgr.check("/api/infer", "user1") is True
        for _ in range(9):
            mgr.check("/api/infer", "user1")
        assert mgr.check("/api/infer", "user1") is True

    def test_rate_limit_manager_no_rule(self):
        mgr = RateLimitManager()
        assert mgr.check("/unknown", "user1") is True
