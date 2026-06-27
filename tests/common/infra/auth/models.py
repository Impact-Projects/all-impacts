from datetime import datetime, timezone
from typing import Any, Optional
from uuid import uuid4


class TeamMembership:
    def __init__(
        self,
        user_id: str,
        team_id: str,
        role: str = "viewer",
        joined_at: Optional[str] = None,
    ) -> None:
        self.user_id = user_id
        self.team_id = team_id
        self.role = role
        self.joined_at = joined_at or datetime.now(timezone.utc).isoformat()

    def to_dict(self) -> dict[str, Any]:
        return {
            "user_id": self.user_id,
            "team_id": self.team_id,
            "role": self.role,
            "joined_at": self.joined_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TeamMembership":
        return cls(
            user_id=data["user_id"],
            team_id=data["team_id"],
            role=data.get("role", "viewer"),
            joined_at=data.get("joined_at"),
        )


class User:
    def __init__(
        self,
        email: str,
        name: str,
        hashed_password: str,
        user_id: Optional[str] = None,
        preferences: Optional[dict[str, Any]] = None,
        created_at: Optional[str] = None,
    ) -> None:
        self.id = user_id or str(uuid4())
        self.email = email
        self.name = name
        self.hashed_password = hashed_password
        self.preferences = preferences or {}
        self.teams: list[TeamMembership] = []
        self.api_key_ids: list[str] = []
        self.created_at = created_at or datetime.now(timezone.utc).isoformat()

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "email": self.email,
            "name": self.name,
            "preferences": self.preferences,
            "teams": [t.to_dict() for t in self.teams],
            "api_key_ids": self.api_key_ids,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "User":
        user = cls(
            email=data["email"],
            name=data["name"],
            hashed_password=data["hashed_password"],
            user_id=data.get("id"),
            preferences=data.get("preferences"),
            created_at=data.get("created_at"),
        )
        user.teams = [TeamMembership.from_dict(t) for t in data.get("teams", [])]
        user.api_key_ids = data.get("api_key_ids", [])
        return user


class Team:
    def __init__(
        self,
        name: str,
        team_id: Optional[str] = None,
        settings: Optional[dict[str, Any]] = None,
        created_at: Optional[str] = None,
    ) -> None:
        self.id = team_id or str(uuid4())
        self.name = name
        self.settings = settings or {}
        self.members: list[TeamMembership] = []
        self.project_ids: list[str] = []
        self.created_at = created_at or datetime.now(timezone.utc).isoformat()

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "settings": self.settings,
            "members": [m.to_dict() for m in self.members],
            "project_ids": self.project_ids,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Team":
        team = cls(
            name=data["name"],
            team_id=data.get("id"),
            settings=data.get("settings"),
            created_at=data.get("created_at"),
        )
        team.members = [TeamMembership.from_dict(m) for m in data.get("members", [])]
        team.project_ids = data.get("project_ids", [])
        return team


class StoredAPIKey:
    def __init__(
        self,
        key_id: str,
        user_id: str,
        name: str,
        key_hash: str,
        key_prefix: str,
        is_active: bool = True,
        last_used_at: Optional[str] = None,
        created_at: Optional[str] = None,
    ) -> None:
        self.key_id = key_id
        self.user_id = user_id
        self.name = name
        self.key_hash = key_hash
        self.key_prefix = key_prefix
        self.is_active = is_active
        self.last_used_at = last_used_at
        self.created_at = created_at or datetime.now(timezone.utc).isoformat()

    def to_dict(self) -> dict[str, Any]:
        return {
            "key_id": self.key_id,
            "user_id": self.user_id,
            "name": self.name,
            "key_prefix": self.key_prefix,
            "is_active": self.is_active,
            "last_used_at": self.last_used_at,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StoredAPIKey":
        return cls(
            key_id=data["key_id"],
            user_id=data["user_id"],
            name=data["name"],
            key_hash=data["key_hash"],
            key_prefix=data.get("key_prefix", data["key_hash"][:8]),
            is_active=data.get("is_active", True),
            last_used_at=data.get("last_used_at"),
            created_at=data.get("created_at"),
        )
