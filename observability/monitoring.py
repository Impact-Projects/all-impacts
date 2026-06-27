import os
import platform
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Dict, List, Optional, Set, Tuple, Union


@dataclass
class SystemSnapshot:
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%S.") +
        f"{datetime.now(timezone.utc).microsecond // 1000:03d}Z"
    )
    gpu_memory_used_mb: float = 0.0
    gpu_memory_total_mb: float = 0.0
    gpu_utilization_percent: float = 0.0
    cpu_percent: float = 0.0
    cpu_count: int = 0
    memory_used_mb: float = 0.0
    memory_total_mb: float = 0.0
    memory_percent: float = 0.0
    disk_used_mb: float = 0.0
    disk_free_mb: float = 0.0
    disk_total_mb: float = 0.0
    disk_percent: float = 0.0
    queue_depth: int = 0
    active_models: int = 0
    active_requests: int = 0
    load_average_1m: float = 0.0
    load_average_5m: float = 0.0
    load_average_15m: float = 0.0
    network_bytes_sent: float = 0.0
    network_bytes_recv: float = 0.0
    process_memory_mb: float = 0.0
    thread_count: int = 0
    uptime_seconds: float = 0.0

    def to_dict(self) -> Dict[str, object]:
        return {
            "timestamp": self.timestamp,
            "gpu_memory_used_mb": self.gpu_memory_used_mb,
            "gpu_memory_total_mb": self.gpu_memory_total_mb,
            "gpu_utilization_percent": self.gpu_utilization_percent,
            "cpu_percent": self.cpu_percent,
            "cpu_count": self.cpu_count,
            "memory_used_mb": self.memory_used_mb,
            "memory_total_mb": self.memory_total_mb,
            "memory_percent": self.memory_percent,
            "disk_used_mb": self.disk_used_mb,
            "disk_free_mb": self.disk_free_mb,
            "disk_total_mb": self.disk_total_mb,
            "disk_percent": self.disk_percent,
            "queue_depth": self.queue_depth,
            "active_models": self.active_models,
            "active_requests": self.active_requests,
            "load_average_1m": self.load_average_1m,
            "load_average_5m": self.load_average_5m,
            "load_average_15m": self.load_average_15m,
            "network_bytes_sent": self.network_bytes_sent,
            "network_bytes_recv": self.network_bytes_recv,
            "process_memory_mb": self.process_memory_mb,
            "thread_count": self.thread_count,
            "uptime_seconds": self.uptime_seconds,
        }


CollectorFn = Callable[[], Dict[str, float]]
HealthCheckFn = Callable[[], Tuple[bool, str]]
SnapshotCallback = Callable[[SystemSnapshot], None]


@dataclass
class HealthStatus:
    healthy: bool
    checks: Dict[str, Tuple[bool, str]] = field(default_factory=dict)
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%S.") +
        f"{datetime.now(timezone.utc).microsecond // 1000:03d}Z"
    )

    def to_dict(self) -> Dict[str, object]:
        return {
            "healthy": self.healthy,
            "checks": {k: {"ok": v[0], "message": v[1]}
                       for k, v in self.checks.items()},
            "timestamp": self.timestamp,
        }

    def to_json(self) -> str:
        import json
        return json.dumps(self.to_dict(), default=str)


class SystemMonitor:
    def __init__(self, collection_interval_sec: float = 15.0) -> None:
        self._interval = collection_interval_sec
        self._collectors: Dict[str, CollectorFn] = {}
        self._health_checks: Dict[str, HealthCheckFn] = {}
        self._snapshots: deque = deque(maxlen=10000)
        self._latest: SystemSnapshot = SystemSnapshot()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._gpu_collectors: List[CollectorFn] = []
        self._snapshot_callbacks: List[SnapshotCallback] = []
        self._start_time: float = time.time()
        self._register_defaults()

    def _register_defaults(self) -> None:
        self.register_collector("cpu_percent", self._collect_cpu)
        self.register_collector("cpu_count", self._collect_cpu_count)
        self.register_collector("memory_used_mb", self._collect_memory_used)
        self.register_collector("memory_total_mb", self._collect_memory_total)
        self.register_collector("memory_percent", self._collect_memory_percent)
        self.register_collector("disk_used_mb", self._collect_disk_used)
        self.register_collector("disk_free_mb", self._collect_disk_free)
        self.register_collector("disk_total_mb", self._collect_disk_total)
        self.register_collector("disk_percent", self._collect_disk_percent)
        self.register_collector("thread_count", self._collect_thread_count)
        self.register_collector("process_memory_mb", self._collect_process_memory)

    @staticmethod
    def _try_import_psutil() -> bool:
        try:
            import psutil  # noqa: F401
            return True
        except ImportError:
            return False

    def _collect_cpu(self) -> float:
        if self._try_import_psutil():
            import psutil
            return psutil.cpu_percent(interval=0.1)
        return 0.0

    def _collect_cpu_count(self) -> float:
        if self._try_import_psutil():
            import psutil
            return float(psutil.cpu_count())
        return float(os.cpu_count() or 1)

    def _collect_memory_used(self) -> float:
        if self._try_import_psutil():
            import psutil
            return psutil.virtual_memory().used / (1024 * 1024)
        return 0.0

    def _collect_memory_total(self) -> float:
        if self._try_import_psutil():
            import psutil
            return psutil.virtual_memory().total / (1024 * 1024)
        return 0.0

    def _collect_memory_percent(self) -> float:
        if self._try_import_psutil():
            import psutil
            return psutil.virtual_memory().percent
        return 0.0

    def _collect_disk_used(self) -> float:
        if self._try_import_psutil():
            import psutil
            try:
                return psutil.disk_usage(os.path.abspath(os.sep)).used / (1024 * 1024)
            except PermissionError:
                return 0.0
        return 0.0

    def _collect_disk_free(self) -> float:
        if self._try_import_psutil():
            import psutil
            try:
                return psutil.disk_usage(os.path.abspath(os.sep)).free / (1024 * 1024)
            except PermissionError:
                return 0.0
        return 0.0

    def _collect_disk_total(self) -> float:
        if self._try_import_psutil():
            import psutil
            try:
                return psutil.disk_usage(os.path.abspath(os.sep)).total / (1024 * 1024)
            except PermissionError:
                return 0.0
        return 0.0

    def _collect_disk_percent(self) -> float:
        if self._try_import_psutil():
            import psutil
            try:
                return psutil.disk_usage(os.path.abspath(os.sep)).percent
            except PermissionError:
                return 0.0
        return 0.0

    def _collect_thread_count(self) -> float:
        if self._try_import_psutil():
            import psutil
            try:
                return float(psutil.Process().num_threads())
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                return 0.0
        return float(threading.active_count())

    def _collect_process_memory(self) -> float:
        if self._try_import_psutil():
            import psutil
            try:
                proc = psutil.Process()
                return proc.memory_info().rss / (1024 * 1024)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                return 0.0
        return 0.0

    def register_gpu_collector(self, collector: CollectorFn) -> None:
        self._gpu_collectors.append(collector)

    def register_collector(self, name: str, collector: CollectorFn) -> None:
        self._collectors[name] = collector

    def register_health_check(self, name: str, check: HealthCheckFn) -> None:
        self._health_checks[name] = check

    def on_snapshot(self, callback: SnapshotCallback) -> None:
        self._snapshot_callbacks.append(callback)

    def collect_snapshot(self, queue_depth: int = 0,
                         active_models: int = 0,
                         active_requests: int = 0) -> SystemSnapshot:
        collected: Dict[str, float] = {}
        for name, collector in self._collectors.items():
            try:
                collected[name] = collector()
            except Exception:
                collected[name] = 0.0
        gpu_mem_used = 0.0
        gpu_mem_total = 0.0
        gpu_util = 0.0
        for gpu_collector in self._gpu_collectors:
            try:
                result = gpu_collector()
                gpu_mem_used = max(gpu_mem_used,
                                   result.get("memory_used_mb", 0.0))
                gpu_mem_total = max(gpu_mem_total,
                                    result.get("memory_total_mb", 0.0))
                gpu_util = max(gpu_util,
                               result.get("utilization_percent", 0.0))
            except Exception:
                pass
        load_1m = 0.0
        load_5m = 0.0
        load_15m = 0.0
        net_sent = 0.0
        net_recv = 0.0
        if self._try_import_psutil():
            import psutil
            try:
                load_1m, load_5m, load_15m = psutil.getloadavg()
            except (AttributeError, OSError):
                pass
            try:
                net_io = psutil.net_io_counters()
                net_sent = net_io.bytes_sent / (1024 * 1024)
                net_recv = net_io.bytes_recv / (1024 * 1024)
            except (AttributeError, OSError):
                pass
        elif hasattr(os, "getloadavg"):
            try:
                load_1m, load_5m, load_15m = os.getloadavg()
            except (AttributeError, OSError):
                pass
        snapshot = SystemSnapshot(
            gpu_memory_used_mb=gpu_mem_used,
            gpu_memory_total_mb=gpu_mem_total,
            gpu_utilization_percent=gpu_util,
            cpu_percent=collected.get("cpu_percent", 0.0),
            cpu_count=int(collected.get("cpu_count", 0)),
            memory_used_mb=collected.get("memory_used_mb", 0.0),
            memory_total_mb=collected.get("memory_total_mb", 0.0),
            memory_percent=collected.get("memory_percent", 0.0),
            disk_used_mb=collected.get("disk_used_mb", 0.0),
            disk_free_mb=collected.get("disk_free_mb", 0.0),
            disk_total_mb=collected.get("disk_total_mb", 0.0),
            disk_percent=collected.get("disk_percent", 0.0),
            queue_depth=queue_depth,
            active_models=active_models,
            active_requests=active_requests,
            load_average_1m=load_1m,
            load_average_5m=load_5m,
            load_average_15m=load_15m,
            network_bytes_sent=net_sent,
            network_bytes_recv=net_recv,
            process_memory_mb=collected.get("process_memory_mb", 0.0),
            thread_count=int(collected.get("thread_count", 0)),
            uptime_seconds=time.time() - self._start_time,
        )
        with self._lock:
            self._snapshots.append(snapshot)
            self._latest = snapshot
        for cb in self._snapshot_callbacks:
            try:
                cb(snapshot)
            except Exception:
                pass
        return snapshot

    def check_health(self) -> HealthStatus:
        results: Dict[str, Tuple[bool, str]] = {}
        for name, check in self._health_checks.items():
            try:
                ok, msg = check()
                results[name] = (ok, msg)
            except Exception as exc:
                results[name] = (False, str(exc))
        all_healthy = all(v[0] for v in results.values()) if results else True
        return HealthStatus(healthy=all_healthy, checks=results)

    def _default_health_checks(self) -> Dict[str, HealthCheckFn]:
        return {
            "disk_space": lambda: (True, "OK"),
        }

    def get_latest_snapshot(self) -> SystemSnapshot:
        with self._lock:
            return self._latest

    def get_snapshots(self, count: Optional[int] = None) -> List[SystemSnapshot]:
        with self._lock:
            all_snapshots = list(self._snapshots)
        if count is not None:
            return all_snapshots[-count:]
        return all_snapshots

    def get_snapshot_count(self) -> int:
        with self._lock:
            return len(self._snapshots)

    def get_average_cpu(self, window: int = 5) -> float:
        snapshots = self.get_snapshots(window)
        if not snapshots:
            return 0.0
        return sum(s.cpu_percent for s in snapshots) / len(snapshots)

    def get_average_gpu_memory(self, window: int = 5) -> float:
        snapshots = self.get_snapshots(window)
        if not snapshots:
            return 0.0
        return sum(s.gpu_memory_used_mb for s in snapshots) / len(snapshots)

    def to_dict(self) -> Dict[str, object]:
        return {
            "running": self._running,
            "interval_sec": self._interval,
            "snapshot_count": self.get_snapshot_count(),
            "latest": self._latest.to_dict(),
            "health": self.check_health().to_dict(),
        }

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._start_time = time.time()
        self._thread = threading.Thread(
            target=self._loop, daemon=True, name="system-monitor")
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=5.0)
            self._thread = None

    def _loop(self) -> None:
        while self._running:
            self.collect_snapshot()
            time.sleep(self._interval)
