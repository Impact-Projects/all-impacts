import json
import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set, Tuple


class DriftSignal(Enum):
    MAD_VISION_WEIGHT_MEAN = "mad_vision_weight_mean"
    LIME_VISUAL_RATIO_MEAN = "lime_visual_ratio_mean"
    ARA_AMPLIFICATION_RATE = "ara_amplification_rate"
    AVCR_INTERRUPTION_RATE = "avcr_interruption_rate"
    BENCHMARK_SCORE = "benchmark_score"


DRIFT_SIGNAL_DISPLAY_NAMES: Dict[DriftSignal, str] = {
    DriftSignal.MAD_VISION_WEIGHT_MEAN: "MAD Vision Weight Mean",
    DriftSignal.LIME_VISUAL_RATIO_MEAN: "LIME Visual Ratio Mean",
    DriftSignal.ARA_AMPLIFICATION_RATE: "ARA Amplification Rate",
    DriftSignal.AVCR_INTERRUPTION_RATE: "AVCR Interruption Rate",
    DriftSignal.BENCHMARK_SCORE: "Benchmark Score",
}


@dataclass
class DriftConfig:
    signal: DriftSignal
    window_size: int = 3600
    std_threshold: float = 2.0
    sustained_seconds: float = 600.0
    rate_increase_threshold: float = 0.5
    absolute_drop_threshold: Optional[float] = None
    absolute_rise_threshold: Optional[float] = None
    min_samples: int = 10
    enabled: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "signal": self.signal.value,
            "window_size": self.window_size,
            "std_threshold": self.std_threshold,
            "sustained_seconds": self.sustained_seconds,
            "rate_increase_threshold": self.rate_increase_threshold,
            "absolute_drop_threshold": self.absolute_drop_threshold,
            "absolute_rise_threshold": self.absolute_rise_threshold,
            "min_samples": self.min_samples,
            "enabled": self.enabled,
        }

    @staticmethod
    def defaults() -> Dict[DriftSignal, "DriftConfig"]:
        return {
            DriftSignal.MAD_VISION_WEIGHT_MEAN: DriftConfig(
                signal=DriftSignal.MAD_VISION_WEIGHT_MEAN,
                window_size=3600, std_threshold=2.0, min_samples=10,
            ),
            DriftSignal.LIME_VISUAL_RATIO_MEAN: DriftConfig(
                signal=DriftSignal.LIME_VISUAL_RATIO_MEAN,
                window_size=3600, sustained_seconds=600.0,
                absolute_drop_threshold=0.25, min_samples=10,
            ),
            DriftSignal.ARA_AMPLIFICATION_RATE: DriftConfig(
                signal=DriftSignal.ARA_AMPLIFICATION_RATE,
                window_size=3600, rate_increase_threshold=0.5, min_samples=10,
            ),
            DriftSignal.AVCR_INTERRUPTION_RATE: DriftConfig(
                signal=DriftSignal.AVCR_INTERRUPTION_RATE,
                window_size=3600, rate_increase_threshold=1.0, min_samples=10,
            ),
            DriftSignal.BENCHMARK_SCORE: DriftConfig(
                signal=DriftSignal.BENCHMARK_SCORE,
                window_size=1, absolute_drop_threshold=0.03, min_samples=1,
            ),
        }


@dataclass
class DriftRecord:
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%S.") +
        f"{datetime.now(timezone.utc).microsecond // 1000:03d}Z"
    )
    signal: DriftSignal = DriftSignal.MAD_VISION_WEIGHT_MEAN
    value: float = 0.0
    baseline_mean: float = 0.0
    baseline_std: float = 0.0
    z_score: float = 0.0
    drifted: bool = False
    message: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "signal": self.signal.value,
            "value": self.value,
            "baseline_mean": self.baseline_mean,
            "baseline_std": self.baseline_std,
            "z_score": round(self.z_score, 4),
            "drifted": self.drifted,
            "message": self.message,
        }


class SlidingWindowStatistics:
    def __init__(self, maxlen: int = 3600) -> None:
        self._values: deque = deque(maxlen=maxlen)
        self._timestamps: deque = deque(maxlen=maxlen)
        self._maxlen = maxlen
        self._lock = threading.Lock()

    def add(self, value: float, timestamp: Optional[float] = None) -> None:
        with self._lock:
            self._values.append(value)
            self._timestamps.append(timestamp or time.time())

    @property
    def count(self) -> int:
        with self._lock:
            return len(self._values)

    @property
    def maxlen(self) -> int:
        return self._maxlen

    def values(self) -> List[float]:
        with self._lock:
            return list(self._values)

    def timestamps(self) -> List[float]:
        with self._lock:
            return list(self._timestamps)

    def sum(self) -> float:
        with self._lock:
            return sum(self._values)

    def mean(self) -> float:
        with self._lock:
            n = len(self._values)
            if n == 0:
                return 0.0
            return sum(self._values) / n

    def std(self, ddof: int = 1) -> float:
        with self._lock:
            n = len(self._values)
            if n < 2:
                return 0.0
            m = sum(self._values) / n
            variance = sum((x - m) ** 2 for x in self._values) / (n - ddof)
            return math.sqrt(variance)

    def z_score(self, value: float) -> float:
        m = self.mean()
        s = self.std()
        if s == 0:
            return 0.0
        return (value - m) / s

    def recent_values(self, seconds: float) -> List[float]:
        cutoff = time.time() - seconds
        with self._lock:
            return [v for v, t in zip(self._values, self._timestamps)
                    if t >= cutoff]

    def min(self) -> float:
        with self._lock:
            return min(self._values) if self._values else 0.0

    def max(self) -> float:
        with self._lock:
            return max(self._values) if self._values else 0.0

    def clear(self) -> None:
        with self._lock:
            self._values.clear()
            self._timestamps.clear()


class DriftDetector:
    def __init__(self,
                 configs: Optional[Dict[DriftSignal, DriftConfig]] = None) -> None:
        self._configs = configs or DriftConfig.defaults()
        self._windows: Dict[DriftSignal, SlidingWindowStatistics] = {
            signal: SlidingWindowStatistics(maxlen=cfg.window_size)
            for signal, cfg in self._configs.items() if cfg.enabled
        }
        self._records: Dict[DriftSignal, List[DriftRecord]] = {}
        self._lock = threading.Lock()
        self._drift_callbacks: List[Callable[[DriftRecord], None]] = []
        self._baseline_lock = threading.Lock()
        self._baselines: Dict[DriftSignal, Dict[str, float]] = {}

    @property
    def configs(self) -> Dict[DriftSignal, DriftConfig]:
        return dict(self._configs)

    def set_config(self, signal: DriftSignal, config: DriftConfig) -> None:
        self._configs[signal] = config
        if config.enabled and signal not in self._windows:
            self._windows[signal] = SlidingWindowStatistics(
                maxlen=config.window_size)
        elif not config.enabled and signal in self._windows:
            del self._windows[signal]

    def record(self, signal: DriftSignal, value: float) -> DriftRecord:
        config = self._configs.get(signal)
        if config is None:
            raise ValueError(f"No config for signal {signal}")
        if not config.enabled:
            return DriftRecord(
                signal=signal, value=value,
                message=f"Signal {signal.value} monitoring is disabled",
            )
        window = self._windows.get(signal)
        if window is None:
            raise ValueError(f"No window for signal {signal}")
        window.add(value)
        record = self._evaluate(signal, window, config, value)
        with self._lock:
            self._records.setdefault(signal, []).append(record)
        for callback in self._drift_callbacks:
            try:
                callback(record)
            except Exception:
                pass
        return record

    def record_batch(self, signal: DriftSignal,
                     values: List[Tuple[float, Optional[float]]]) -> List[DriftRecord]:
        return [self.record(signal, v) for v, _ in values]

    def _evaluate(self, signal: DriftSignal,
                  window: SlidingWindowStatistics,
                  config: DriftConfig, value: float) -> DriftRecord:
        n = window.count
        baseline_mean = window.mean()
        baseline_std = window.std()
        z = window.z_score(value) if n >= config.min_samples else 0.0
        drifted = False
        message = ""
        if n < config.min_samples:
            message = (
                f"Collecting baseline for {signal.value} "
                f"({n}/{config.min_samples} samples)"
            )
        elif signal == DriftSignal.BENCHMARK_SCORE:
            all_vals = window.values()
            if len(all_vals) >= 2:
                prev = all_vals[-2]
                delta = prev - value
                if config.absolute_drop_threshold is not None and \
                   delta > config.absolute_drop_threshold:
                    drifted = True
                    message = (
                        f"Benchmark score dropped from {prev:.4f} "
                        f"to {value:.4f} (delta={delta:.4f}, "
                        f"threshold={config.absolute_drop_threshold})"
                    )
                elif config.absolute_rise_threshold is not None and \
                     (value - prev) > config.absolute_rise_threshold:
                    drifted = True
                    message = (
                        f"Benchmark score rose from {prev:.4f} "
                        f"to {value:.4f} (delta={delta:.4f})"
                    )
                else:
                    message = f"Benchmark score {value:.4f} within range"
        elif signal == DriftSignal.LIME_VISUAL_RATIO_MEAN:
            if config.absolute_drop_threshold is not None:
                sustained = window.recent_values(config.sustained_seconds)
                if len(sustained) >= config.min_samples:
                    sustained_mean = sum(sustained) / len(sustained)
                    if sustained_mean < config.absolute_drop_threshold:
                        drifted = True
                        message = (
                            f"LIME visual ratio sustained below "
                            f"{config.absolute_drop_threshold} for "
                            f"{config.sustained_seconds}s "
                            f"(mean={sustained_mean:.4f})"
                        )
                    else:
                        message = (
                            f"LIME visual ratio {value:.4f} above "
                            f"sustained threshold"
                        )
                else:
                    message = (
                        f"LIME visual ratio {value:.4f}, "
                        f"gathering sustained data"
                    )
        elif signal in (DriftSignal.ARA_AMPLIFICATION_RATE,
                        DriftSignal.AVCR_INTERRUPTION_RATE):
            if z > config.std_threshold:
                rate_inc = (value - baseline_mean) / max(baseline_mean, 1e-9)
                if rate_inc > config.rate_increase_threshold:
                    drifted = True
                    message = (
                        f"{DRIFT_SIGNAL_DISPLAY_NAMES.get(signal, signal.value)} "
                        f"increased {rate_inc * 100:.1f}% above baseline "
                        f"(z={z:.2f}, threshold="
                        f"{config.rate_increase_threshold * 100:.0f}%)"
                    )
                else:
                    message = (
                        f"{signal.value} {value:.4f} within "
                        f"rate threshold"
                    )
            else:
                message = f"{signal.value} {value:.4f} within normal range"
        else:
            if abs(z) > config.std_threshold:
                drifted = True
                direction = "above" if z > 0 else "below"
                message = (
                    f"{DRIFT_SIGNAL_DISPLAY_NAMES.get(signal, signal.value)} "
                    f"z-score {z:.2f} {direction} threshold "
                    f"{config.std_threshold} "
                    f"(value={value:.4f}, mean={baseline_mean:.4f})"
                )
            else:
                message = f"{signal.value} {value:.4f} within normal range"
        return DriftRecord(
            signal=signal, value=value,
            baseline_mean=baseline_mean, baseline_std=baseline_std,
            z_score=z, drifted=drifted, message=message,
        )

    def get_records(self, signal: DriftSignal,
                    max_records: Optional[int] = None,
                    only_drifted: bool = False) -> List[DriftRecord]:
        with self._lock:
            records = list(self._records.get(signal, []))
        if only_drifted:
            records = [r for r in records if r.drifted]
        if max_records is not None:
            return records[-max_records:]
        return records

    def get_all_records(
        self, max_per_signal: Optional[int] = None
    ) -> Dict[str, List[Dict[str, Any]]]:
        result: Dict[str, List[Dict[str, Any]]] = {}
        for signal in DriftSignal:
            records = self.get_records(signal, max_records=max_per_signal)
            result[signal.value] = [r.to_dict() for r in records]
        return result

    def get_latest_drift(self) -> Dict[str, Optional[Dict[str, Any]]]:
        result: Dict[str, Optional[Dict[str, Any]]] = {}
        for signal in DriftSignal:
            records = self.get_records(signal, max_records=1)
            result[signal.value] = records[0].to_dict() if records else None
        return result

    def get_drifted_signals(self) -> Dict[str, DriftRecord]:
        result: Dict[str, DriftRecord] = {}
        for signal in DriftSignal:
            records = self.get_records(signal, max_records=1, only_drifted=True)
            if records:
                result[signal.value] = records[0]
        return result

    def get_window_statistics(self, signal: DriftSignal) -> Dict[str, float]:
        window = self._windows.get(signal)
        if window is None:
            return {"count": 0, "mean": 0.0, "std": 0.0,
                    "min": 0.0, "max": 0.0}
        return {
            "count": window.count,
            "mean": window.mean(),
            "std": window.std(),
            "min": window.min(),
            "max": window.max(),
        }

    def get_all_window_statistics(self) -> Dict[str, Dict[str, float]]:
        return {
            signal.value: self.get_window_statistics(signal)
            for signal in DriftSignal
        }

    def on_drift(self, callback: Callable[[DriftRecord], None]) -> None:
        self._drift_callbacks.append(callback)

    def clear_records(self, signal: Optional[DriftSignal] = None) -> None:
        with self._lock:
            if signal:
                self._records.pop(signal, None)
            else:
                self._records.clear()

    def reset_window(self, signal: Optional[DriftSignal] = None) -> None:
        if signal:
            w = self._windows.get(signal)
            if w:
                w.clear()
        else:
            for w in self._windows.values():
                w.clear()

    def set_baseline(self, signal: DriftSignal,
                     mean: float, std: float) -> None:
        with self._baseline_lock:
            self._baselines[signal] = {"mean": mean, "std": std}

    def get_baseline(self, signal: DriftSignal) -> Optional[Dict[str, float]]:
        with self._baseline_lock:
            return self._baselines.get(signal)

    def summary(self) -> Dict[str, Any]:
        return {
            "monitored_signals": [s.value for s in self._windows.keys()],
            "total_records": sum(
                len(records) for records in self._records.values()),
            "window_statistics": self.get_all_window_statistics(),
            "latest_drift": self.get_latest_drift(),
            "drifted_signals": {
                k: v.to_dict()
                for k, v in self.get_drifted_signals().items()
            },
        }

    def to_json(self, indent: Optional[int] = None) -> str:
        return json.dumps(self.summary(), indent=indent, default=str)
