import json
import os
import threading
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set, Tuple


class ThresholdType(Enum):
    GREATER_THAN = "gt"
    LESS_THAN = "lt"
    GREATER_OR_EQUAL = "ge"
    LESS_OR_EQUAL = "le"
    EQUAL = "eq"
    NOT_EQUAL = "ne"
    Z_SCORE = "z_score"


THRESHOLD_FUNCTIONS: Dict[ThresholdType, Callable[[float, float], bool]] = {
    ThresholdType.GREATER_THAN: lambda v, t: v > t,
    ThresholdType.LESS_THAN: lambda v, t: v < t,
    ThresholdType.GREATER_OR_EQUAL: lambda v, t: v >= t,
    ThresholdType.LESS_OR_EQUAL: lambda v, t: v <= t,
    ThresholdType.EQUAL: lambda v, t: abs(v - t) < 1e-9,
    ThresholdType.NOT_EQUAL: lambda v, t: abs(v - t) >= 1e-9,
}


class AlertSeverity(Enum):
    DEBUG = "debug"
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


SEVERITY_ORDER: Dict[AlertSeverity, int] = {
    AlertSeverity.DEBUG: 0,
    AlertSeverity.INFO: 1,
    AlertSeverity.WARNING: 2,
    AlertSeverity.ERROR: 3,
    AlertSeverity.CRITICAL: 4,
}


@dataclass
class Alert:
    alert_id: str = ""
    rule_name: str = ""
    metric_name: str = ""
    metric_value: float = 0.0
    threshold_value: float = 0.0
    severity: AlertSeverity = AlertSeverity.WARNING
    message: str = ""
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%S.") +
        f"{datetime.now(timezone.utc).microsecond // 1000:03d}Z"
    )
    labels: Dict[str, str] = field(default_factory=dict)
    acknowledged: bool = False
    tags: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "alert_id": self.alert_id,
            "rule_name": self.rule_name,
            "metric_name": self.metric_name,
            "metric_value": self.metric_value,
            "threshold_value": self.threshold_value,
            "severity": self.severity.value,
            "message": self.message,
            "timestamp": self.timestamp,
            "labels": dict(self.labels),
            "acknowledged": self.acknowledged,
            "tags": list(self.tags),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), default=str)

    def acknowledge(self) -> None:
        self.acknowledged = True


class NotificationChannel(ABC):
    @abstractmethod
    def send(self, alert: Alert) -> bool:
        ...

    @abstractmethod
    def name(self) -> str:
        ...

    @abstractmethod
    def describe(self) -> str:
        ...


class ConsoleChannel(NotificationChannel):
    def __init__(self, min_severity: AlertSeverity = AlertSeverity.DEBUG) -> None:
        self._min_severity = min_severity

    def send(self, alert: Alert) -> bool:
        if SEVERITY_ORDER.get(alert.severity, 0) < \
           SEVERITY_ORDER.get(self._min_severity, 0):
            return False
        tag = alert.severity.value.upper()
        print(f"[{tag}] {alert.timestamp} {alert.rule_name}: {alert.message}")
        return True

    def name(self) -> str:
        return "console"

    def describe(self) -> str:
        return f"ConsoleChannel(min_severity={self._min_severity.value})"


class FileChannel(NotificationChannel):
    def __init__(self, path: str) -> None:
        self._path = path
        self._lock = threading.Lock()
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)

    def send(self, alert: Alert) -> bool:
        try:
            with self._lock:
                with open(self._path, "a", encoding="utf-8") as f:
                    f.write(alert.to_json() + "\n")
            return True
        except OSError:
            return False

    def name(self) -> str:
        return f"file:{self._path}"

    def describe(self) -> str:
        return f"FileChannel(path={self._path})"


class WebhookChannel(NotificationChannel):
    def __init__(self, url: str,
                 headers: Optional[Dict[str, str]] = None,
                 timeout: float = 10.0) -> None:
        self._url = url
        self._headers = dict(headers or {
            "Content-Type": "application/json",
        })
        self._timeout = timeout

    def send(self, alert: Alert) -> bool:
        try:
            import urllib.request
            data = alert.to_json().encode("utf-8")
            req = urllib.request.Request(
                self._url, data=data,
                headers=self._headers, method="POST",
            )
            urllib.request.urlopen(req, timeout=self._timeout)
            return True
        except Exception:
            return False

    def name(self) -> str:
        return f"webhook:{self._url}"

    def describe(self) -> str:
        return (f"WebhookChannel(url={self._url}, "
                f"timeout={self._timeout}s)")


@dataclass
class AlertRule:
    name: str
    metric_name: str
    threshold_type: ThresholdType
    threshold_value: float
    severity: AlertSeverity = AlertSeverity.WARNING
    description: str = ""
    cooldown_seconds: float = 300.0
    enabled: bool = True
    labels: Dict[str, str] = field(default_factory=dict)
    max_firings: int = 0

    def evaluate(self, metric_value: float) -> bool:
        if not self.enabled:
            return False
        func = THRESHOLD_FUNCTIONS.get(self.threshold_type)
        if func is None:
            return False
        return func(metric_value, self.threshold_value)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "metric_name": self.metric_name,
            "threshold_type": self.threshold_type.value,
            "threshold_value": self.threshold_value,
            "severity": self.severity.value,
            "description": self.description,
            "cooldown_seconds": self.cooldown_seconds,
            "enabled": self.enabled,
            "labels": dict(self.labels),
            "max_firings": self.max_firings,
        }


class AlertManager:
    def __init__(self) -> None:
        self._rules: Dict[str, AlertRule] = {}
        self._channels: List[NotificationChannel] = []
        self._alerts: List[Alert] = []
        self._cooldowns: Dict[str, float] = {}
        self._firing_counts: Dict[str, int] = {}
        self._alert_counter: int = 0
        self._lock = threading.Lock()
        self._pre_send_hooks: List[Callable[[Alert], Optional[Alert]]] = []
        self._post_send_hooks: List[Callable[[Alert, bool], None]] = []
        self._on_alert_callbacks: List[Callable[[Alert], None]] = []
        self._running = False

    def add_rule(self, rule: AlertRule) -> None:
        with self._lock:
            self._rules[rule.name] = rule

    def remove_rule(self, name: str) -> Optional[AlertRule]:
        with self._lock:
            return self._rules.pop(name, None)

    def get_rule(self, name: str) -> Optional[AlertRule]:
        with self._lock:
            return self._rules.get(name)

    def get_rules(self) -> List[AlertRule]:
        with self._lock:
            return list(self._rules.values())

    def get_rules_for_metric(self, metric_name: str) -> List[AlertRule]:
        with self._lock:
            return [r for r in self._rules.values()
                    if r.metric_name == metric_name]

    def enable_rule(self, name: str) -> bool:
        with self._lock:
            rule = self._rules.get(name)
            if rule is None:
                return False
            rule.enabled = True
            return True

    def disable_rule(self, name: str) -> bool:
        with self._lock:
            rule = self._rules.get(name)
            if rule is None:
                return False
            rule.enabled = False
            return True

    def add_channel(self, channel: NotificationChannel) -> None:
        with self._lock:
            self._channels.append(channel)

    def remove_channel(self, channel: NotificationChannel) -> None:
        with self._lock:
            self._channels = [c for c in self._channels
                              if c is not channel]

    def get_channels(self) -> List[NotificationChannel]:
        with self._lock:
            return list(self._channels)

    def evaluate_and_alert(
        self, metric_name: str, metric_value: float,
        extra_labels: Optional[Dict[str, str]] = None,
    ) -> List[Alert]:
        triggered: List[Alert] = []
        now = time.time()
        with self._lock:
            for rule in self._rules.values():
                if not rule.enabled:
                    continue
                if rule.metric_name != metric_name:
                    continue
                if not rule.evaluate(metric_value):
                    continue
                last_fire = self._cooldowns.get(rule.name, 0.0)
                if now - last_fire < rule.cooldown_seconds:
                    continue
                firing_count = self._firing_counts.get(rule.name, 0)
                if rule.max_firings > 0 and \
                   firing_count >= rule.max_firings:
                    continue
                self._cooldowns[rule.name] = now
                self._firing_counts[rule.name] = firing_count + 1
                self._alert_counter += 1
                alert = Alert(
                    alert_id=f"alert-{self._alert_counter}-{rule.name}",
                    rule_name=rule.name,
                    metric_name=metric_name,
                    metric_value=metric_value,
                    threshold_value=rule.threshold_value,
                    severity=rule.severity,
                    message=(
                        f"Rule '{rule.name}' fired: "
                        f"{metric_name}={metric_value} "
                        f"({rule.threshold_type.value} "
                        f"{rule.threshold_value})"
                    ),
                    labels={**rule.labels, **(extra_labels or {})},
                )
                triggered.append(alert)
                self._alerts.append(alert)
        for alert in triggered:
            self._send_alert(alert)
            for cb in self._on_alert_callbacks:
                try:
                    cb(alert)
                except Exception:
                    pass
        return triggered

    def _send_alert(self, alert: Alert) -> None:
        for hook in self._pre_send_hooks:
            try:
                result = hook(alert)
                if result is None:
                    return
                alert = result
            except Exception:
                continue
        for channel in self._channels:
            try:
                success = channel.send(alert)
            except Exception:
                success = False
            for hook in self._post_send_hooks:
                try:
                    hook(alert, success)
                except Exception:
                    pass

    def add_pre_send_hook(self,
                          hook: Callable[[Alert], Optional[Alert]]) -> None:
        self._pre_send_hooks.append(hook)

    def add_post_send_hook(self,
                           hook: Callable[[Alert, bool], None]) -> None:
        self._post_send_hooks.append(hook)

    def on_alert(self, callback: Callable[[Alert], None]) -> None:
        self._on_alert_callbacks.append(callback)

    def get_alerts(self, max_records: Optional[int] = None,
                   severity: Optional[AlertSeverity] = None,
                   acknowledged: Optional[bool] = None) -> List[Alert]:
        with self._lock:
            alerts = list(self._alerts)
        if severity is not None:
            alerts = [a for a in alerts if a.severity == severity]
        if acknowledged is not None:
            alerts = [a for a in alerts
                      if a.acknowledged == acknowledged]
        if max_records is not None:
            return alerts[-max_records:]
        return alerts

    def acknowledge_alert(self, alert_id: str) -> bool:
        with self._lock:
            for alert in self._alerts:
                if alert.alert_id == alert_id:
                    alert.acknowledged = True
                    return True
        return False

    def acknowledge_all(self, severity: Optional[AlertSeverity] = None) -> int:
        count = 0
        with self._lock:
            for alert in self._alerts:
                if severity is None or alert.severity == severity:
                    if not alert.acknowledged:
                        alert.acknowledged = True
                        count += 1
        return count

    def clear_alerts(self) -> None:
        with self._lock:
            self._alerts.clear()

    def get_alert_count(self) -> int:
        with self._lock:
            return len(self._alerts)

    def reset_firing_counts(self, rule_name: Optional[str] = None) -> None:
        with self._lock:
            if rule_name:
                self._firing_counts.pop(rule_name, None)
            else:
                self._firing_counts.clear()

    def load_rules(self, rules: List[AlertRule]) -> int:
        count = 0
        for rule in rules:
            self.add_rule(rule)
            count += 1
        return count

    def default_rules(self) -> List[AlertRule]:
        return [
            AlertRule(
                name="high_inference_latency",
                metric_name="inference.latency_ms",
                threshold_type=ThresholdType.GREATER_THAN,
                threshold_value=10000.0,
                severity=AlertSeverity.WARNING,
                description="Inference latency exceeds 10 seconds",
            ),
            AlertRule(
                name="low_tokens_per_second",
                metric_name="inference.tokens_per_second",
                threshold_type=ThresholdType.LESS_THAN,
                threshold_value=5.0,
                severity=AlertSeverity.WARNING,
                description="Token gen speed below 5 tokens/sec",
            ),
            AlertRule(
                name="high_gpu_memory",
                metric_name="gpu.memory_used_mb",
                threshold_type=ThresholdType.GREATER_THAN,
                threshold_value=20000.0,
                severity=AlertSeverity.ERROR,
                description="GPU memory exceeds 20GB",
            ),
            AlertRule(
                name="low_mad_vision_weight",
                metric_name="inference.mad.vision_weight",
                threshold_type=ThresholdType.LESS_THAN,
                threshold_value=0.3,
                severity=AlertSeverity.WARNING,
                description="MAD vision weight below 0.3",
            ),
            AlertRule(
                name="high_avcr_interruption_rate",
                metric_name="inference.avcr.interruption_rate",
                threshold_type=ThresholdType.GREATER_THAN,
                threshold_value=0.5,
                severity=AlertSeverity.WARNING,
                description="AVCR interruption rate > 50%",
            ),
            AlertRule(
                name="low_lime_visual_ratio",
                metric_name="inference.lime.visual_ratio",
                threshold_type=ThresholdType.LESS_THAN,
                threshold_value=0.15,
                severity=AlertSeverity.INFO,
                description="LIME visual ratio critically low",
            ),
        ]
