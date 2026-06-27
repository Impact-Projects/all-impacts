from __future__ import annotations

import logging
import time
from datetime import datetime
from typing import Any, Dict, Iterator, List, Optional, Set, Union

from sdk.client import LMDDClient
from sdk.exceptions import LMDDJobError
from sdk.types import JobInfo, JobLog, JobStatus, PaginatedResponse

logger = logging.getLogger(__name__)

_TERMINAL_STATUSES = {JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED}


class JobsAPI:
    def __init__(self, client: LMDDClient) -> None:
        self._client = client

    def list(
        self,
        status: Optional[Union[JobStatus, str]] = None,
        job_type: Optional[str] = None,
        page: int = 1,
        page_size: int = 20,
    ) -> PaginatedResponse[JobInfo]:
        params: Dict[str, Any] = {"page": page, "page_size": page_size}
        if status is not None:
            params["status"] = status.value if isinstance(status, JobStatus) else status
        if job_type is not None:
            params["type"] = job_type
        response = self._client._get("/jobs", params=params)
        data = response.data
        if not isinstance(data, dict):
            return PaginatedResponse(items=[], total=0, page=page, page_size=page_size, pages=0)
        items = [_dict_to_job_info(j) for j in (data.get("items") or data.get("jobs") or []) if isinstance(j, dict)]
        total = int(data.get("total", len(items)))
        pages = max(1, (total + page_size - 1) // page_size)
        return PaginatedResponse(items=items, total=total, page=page, page_size=page_size, pages=pages)

    def get(self, job_id: str) -> JobInfo:
        response = self._client._get(f"/jobs/{job_id}")
        data = response.data
        if not isinstance(data, dict):
            raise LMDDJobError("Invalid job info response", job_id=job_id)
        return _dict_to_job_info(data)

    def cancel(self, job_id: str) -> bool:
        response = self._client._post(f"/jobs/{job_id}/cancel")
        return response.status_code == 200

    def delete(self, job_id: str) -> bool:
        response = self._client._delete(f"/jobs/{job_id}")
        return response.status_code == 200

    def retry(self, job_id: str) -> JobInfo:
        response = self._client._post(f"/jobs/{job_id}/retry")
        data = response.data
        if not isinstance(data, dict):
            raise LMDDJobError("Invalid job retry response", job_id=job_id)
        return _dict_to_job_info(data)

    def pause(self, job_id: str) -> bool:
        response = self._client._post(f"/jobs/{job_id}/pause")
        return response.status_code == 200

    def resume(self, job_id: str) -> bool:
        response = self._client._post(f"/jobs/{job_id}/resume")
        return response.status_code == 200

    def logs(
        self,
        job_id: str,
        offset: int = 0,
        limit: int = 100,
    ) -> JobLog:
        params: Dict[str, Any] = {"offset": offset, "limit": limit}
        response = self._client._get(f"/jobs/{job_id}/logs", params=params)
        data = response.data
        if not isinstance(data, dict):
            return JobLog(job_id=job_id)
        raw_entries = data.get("entries") or data.get("logs") or []
        parsed_entries: List[Dict[str, Any]] = []
        for entry in raw_entries:
            if isinstance(entry, dict):
                parsed_entries.append({
                    "timestamp": str(entry.get("timestamp", "")),
                    "level": str(entry.get("level", "info")),
                    "message": str(entry.get("message", "")),
                })
            elif isinstance(entry, str):
                parsed_entries.append({"timestamp": "", "level": "info", "message": entry})
        return JobLog(
            job_id=job_id,
            entries=parsed_entries,
            next_offset=int(data.get("next_offset", offset)),
            has_more=bool(data.get("has_more", False)),
        )

    def stream_logs(
        self,
        job_id: str,
        poll_interval: float = 1.0,
    ) -> Iterator[Dict[str, Any]]:
        offset = 0
        seen: Set[str] = set()
        while True:
            job_info = self.get(job_id)
            is_terminal = job_info.status in _TERMINAL_STATUSES
            log_data = self.logs(job_id, offset=offset)
            for entry in log_data.entries:
                entry_key = _log_entry_key(entry)
                if entry_key not in seen:
                    seen.add(entry_key)
                    yield entry
            offset = log_data.next_offset
            if is_terminal:
                remaining = self.logs(job_id, offset=offset)
                for entry in remaining.entries:
                    entry_key = _log_entry_key(entry)
                    if entry_key not in seen:
                        seen.add(entry_key)
                        yield entry
                return
            time.sleep(poll_interval)

    def wait_for_completion(
        self,
        job_id: str,
        poll_interval: float = 5.0,
        timeout: Optional[float] = None,
    ) -> JobInfo:
        start_time = time.monotonic()
        last_progress = -1.0
        stuck_count = 0
        while True:
            job_info = self.get(job_id)
            if job_info.status in _TERMINAL_STATUSES:
                if job_info.status == JobStatus.COMPLETED:
                    logger.info("Job %s completed successfully", job_id)
                elif job_info.status == JobStatus.FAILED:
                    raise LMDDJobError(
                        f"Job {job_id} failed: {job_info.error_message}",
                        job_id=job_id,
                    )
                else:
                    logger.warning("Job %s was cancelled", job_id)
                return job_info
            if job_info.progress == last_progress:
                stuck_count += 1
                if stuck_count >= 12:
                    logger.warning("Job %s progress stuck at %.0f%% for ~60s", job_id, job_info.progress * 100)
            else:
                stuck_count = 0
            last_progress = job_info.progress
            if timeout is not None and (time.monotonic() - start_time) > timeout:
                raise LMDDJobError(
                    f"Job {job_id} did not complete within {timeout:.0f}s",
                    job_id=job_id,
                )
            time.sleep(poll_interval)

    def info(self, job_id: str) -> JobInfo:
        return self.get(job_id)


def _dict_to_job_info(data: Dict[str, Any]) -> JobInfo:
    return JobInfo(
        id=str(data.get("id", "")),
        type=str(data.get("type", "")),
        status=JobStatus(data.get("status", "pending")),
        created_at=_parse_iso(data.get("created_at")),
        updated_at=_parse_iso(data.get("updated_at")),
        progress=float(data.get("progress", 0)),
        message=str(data.get("message", "")),
        error_message=data.get("error_message"),
        result=data.get("result"),
        metadata=dict(data.get("metadata") or {}),
    )


def _parse_iso(value: Any) -> datetime:
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            pass
    return datetime.utcnow()


def _log_entry_key(entry: Dict[str, Any]) -> str:
    return str(entry.get("timestamp", "")) + ":" + str(entry.get("message", ""))
