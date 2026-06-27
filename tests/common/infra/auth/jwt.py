import logging
import time
from datetime import datetime, timezone
from typing import Any, Optional, Union

import jwt as pyjwt

logger = logging.getLogger(__name__)

ALGORITHM_HS256 = "HS256"
ALGORITHM_RS256 = "RS256"


class JWTError(Exception):
    pass


class JWTManager:
    def __init__(
        self,
        secret: str,
        algorithm: str = ALGORITHM_HS256,
        access_token_ttl: int = 3600,
        refresh_token_ttl: int = 86400 * 7,
        public_key: Optional[str] = None,
        private_key: Optional[str] = None,
    ) -> None:
        self._secret = secret
        self._algorithm = algorithm
        self._access_token_ttl = access_token_ttl
        self._refresh_token_ttl = refresh_token_ttl
        self._public_key = public_key
        self._private_key = private_key

    def create_access_token(self, subject: str, extra_claims: Optional[dict[str, Any]] = None) -> str:
        now = int(time.time())
        payload: dict[str, Any] = {
            "sub": subject,
            "iat": now,
            "exp": now + self._access_token_ttl,
            "type": "access",
        }
        if extra_claims:
            payload.update(extra_claims)
        key = self._private_key or self._secret
        return pyjwt.encode(payload, key, algorithm=self._algorithm)

    def create_refresh_token(self, subject: str, extra_claims: Optional[dict[str, Any]] = None) -> str:
        now = int(time.time())
        payload: dict[str, Any] = {
            "sub": subject,
            "iat": now,
            "exp": now + self._refresh_token_ttl,
            "type": "refresh",
        }
        if extra_claims:
            payload.update(extra_claims)
        key = self._private_key or self._secret
        return pyjwt.encode(payload, key, algorithm=self._algorithm)

    def verify(self, token: str, expected_type: Optional[str] = None) -> dict[str, Any]:
        key = self._public_key or self._secret
        try:
            payload = pyjwt.decode(token, key, algorithms=[self._algorithm])
        except pyjwt.ExpiredSignatureError:
            raise JWTError("Token has expired")
        except pyjwt.InvalidTokenError as e:
            raise JWTError(f"Invalid token: {e}")
        if expected_type and payload.get("type") != expected_type:
            raise JWTError(f"Expected token type '{expected_type}', got '{payload.get('type')}'")
        return payload

    def refresh_access_token(self, refresh_token: str) -> tuple[str, str]:
        payload = self.verify(refresh_token, expected_type="refresh")
        subject = payload["sub"]
        new_access = self.create_access_token(subject)
        new_refresh = self.create_refresh_token(subject)
        return new_access, new_refresh

    def decode(self, token: str, verify: bool = True) -> dict[str, Any]:
        if verify:
            return self.verify(token)
        key = self._public_key or self._secret
        return pyjwt.decode(token, key, algorithms=[self._algorithm], options={"verify_exp": False})

    def get_subject(self, token: str) -> str:
        payload = self.decode(token, verify=False)
        return payload.get("sub", "")

    def is_expired(self, token: str) -> bool:
        try:
            self.verify(token)
            return False
        except JWTError:
            return True
