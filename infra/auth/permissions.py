from enum import Enum
from typing import Any, Optional


class Role(str, Enum):
    ADMIN = "admin"
    EDITOR = "editor"
    VIEWER = "viewer"


class Action(str, Enum):
    LOAD_MODEL = "load_model"
    UNLOAD_MODEL = "unload_model"
    RUN_INFERENCE = "run_inference"
    START_TRAINING = "start_training"
    RUN_BENCHMARK = "run_benchmark"
    DELETE_RESULTS = "delete_results"
    MANAGE_TEAM = "manage_team"
    VIEW_SETTINGS = "view_settings"
    GENERATE_API_KEYS = "generate_api_keys"
    CREATE_DATASET = "create_dataset"
    DELETE_DATASET = "delete_dataset"
    VIEW_JOBS = "view_jobs"
    CANCEL_JOBS = "cancel_jobs"
    MANAGE_STORAGE = "manage_storage"


PERMISSION_MATRIX: dict[Role, set[Action]] = {
    Role.ADMIN: {
        Action.LOAD_MODEL,
        Action.UNLOAD_MODEL,
        Action.RUN_INFERENCE,
        Action.START_TRAINING,
        Action.RUN_BENCHMARK,
        Action.DELETE_RESULTS,
        Action.MANAGE_TEAM,
        Action.VIEW_SETTINGS,
        Action.GENERATE_API_KEYS,
        Action.CREATE_DATASET,
        Action.DELETE_DATASET,
        Action.VIEW_JOBS,
        Action.CANCEL_JOBS,
        Action.MANAGE_STORAGE,
    },
    Role.EDITOR: {
        Action.LOAD_MODEL,
        Action.UNLOAD_MODEL,
        Action.RUN_INFERENCE,
        Action.START_TRAINING,
        Action.RUN_BENCHMARK,
        Action.DELETE_RESULTS,
        Action.VIEW_SETTINGS,
        Action.GENERATE_API_KEYS,
        Action.CREATE_DATASET,
        Action.VIEW_JOBS,
        Action.CANCEL_JOBS,
    },
    Role.VIEWER: {
        Action.RUN_INFERENCE,
        Action.RUN_BENCHMARK,
        Action.VIEW_SETTINGS,
        Action.VIEW_JOBS,
    },
}


class PermissionDeniedError(Exception):
    pass


class PermissionChecker:
    def __init__(self, matrix: Optional[dict[Role, set[Action]]] = None) -> None:
        self._matrix = matrix or PERMISSION_MATRIX

    def check(self, role: str, action: str) -> bool:
        try:
            role_enum = Role(role)
            action_enum = Action(action)
        except ValueError:
            return False
        return action_enum in self._matrix.get(role_enum, set())

    def require(self, role: str, action: str) -> None:
        if not self.check(role, action):
            raise PermissionDeniedError(f"Role '{role}' does not have permission for '{action}'")

    def get_allowed_actions(self, role: str) -> list[str]:
        try:
            role_enum = Role(role)
        except ValueError:
            return []
        return [a.value for a in self._matrix.get(role_enum, set())]

    def get_highest_role(self, roles: list[str]) -> Optional[str]:
        priority = {Role.ADMIN: 3, Role.EDITOR: 2, Role.VIEWER: 1}
        best: Optional[str] = None
        best_priority = 0
        for r in roles:
            try:
                role_enum = Role(r)
                p = priority.get(role_enum, 0)
                if p > best_priority:
                    best_priority = p
                    best = r
            except ValueError:
                continue
        return best

    def require_at_least(self, user_role: str, minimum_role: str) -> None:
        priority = {"admin": 3, "editor": 2, "viewer": 1}
        user_p = priority.get(user_role, 0)
        min_p = priority.get(minimum_role, 0)
        if user_p < min_p:
            raise PermissionDeniedError(
                f"Role '{user_role}' is below minimum required role '{minimum_role}'"
            )


class TeamPermissionResolver:
    def __init__(self, checker: Optional[PermissionChecker] = None) -> None:
        self._checker = checker or PermissionChecker()

    def check_team_permission(
        self, team_memberships: list[dict[str, Any]], team_id: str, action: str
    ) -> bool:
        membership = None
        for m in team_memberships:
            if m.get("team_id") == team_id:
                membership = m
                break
        if membership is None:
            return False
        return self._checker.check(membership.get("role", "viewer"), action)

    def require_team_permission(
        self, team_memberships: list[dict[str, Any]], team_id: str, action: str
    ) -> None:
        if not self.check_team_permission(team_memberships, team_id, action):
            raise PermissionDeniedError(
                f"User lacks '{action}' permission on team '{team_id}'"
            )
