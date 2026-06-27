import threading
import time
from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union


Number = Union[int, float]
MetricObserver = Callable[[str, float, Dict[str, str]], None]


class Metric:
    def __init__(self, name: str, description: str,
                 labels: Optional[Dict[str, str]] = None,
                 unit: str = "") -> None:
        self._name = name
        self._description = description
        self._labels = dict(labels or {})
        self._unit = unit
        self._lock = threading.Lock()
        self._observers: List[MetricObserver] = []

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return self._description

    @property
    def labels(self) -> Dict[str, str]:
        return dict(self._labels)

    @property
    def unit(self) -> str:
        return self._unit

    def observe(self, name: str, value: float, labels: Dict[str, str]) -> None:
        for cb in self._observers:
            try:
                cb(name, value, labels)
            except Exception:
                pass

    def add_observer(self, observer: MetricObserver) -> None:
        self._observers.append(observer)

    def _label_key(self, label_values: Dict[str, str]) -> str:
        merged = dict(self._labels)
        merged.update(label_values)
        items = sorted(merged.items())
        return "&".join(f"{k}={v}" for k, v in items)


class Counter(Metric):
    def __init__(self, name: str, description: str,
                 labels: Optional[Dict[str, str]] = None,
                 unit: str = "") -> None:
        super().__init__(name, description, labels, unit)
        self._values: Dict[str, float] = defaultdict(float)

    def inc(self, value: Number = 1,
            labels: Optional[Dict[str, str]] = None) -> None:
        with self._lock:
            key = self._label_key(labels or {})
            self._values[key] += value
            self.observe(self._name, float(self._values[key]),
                         {**self._labels, **(labels or {})})

    def get(self, labels: Optional[Dict[str, str]] = None) -> float:
        with self._lock:
            return self._values.get(self._label_key(labels or {}), 0.0)

    def reset(self, labels: Optional[Dict[str, str]] = None) -> None:
        with self._lock:
            self._values.pop(self._label_key(labels or {}), None)

    def collect(self) -> List[Tuple[str, float, Dict[str, str]]]:
        with self._lock:
            return [(self._name, v, {**self._labels, **self._parse_key(k)})
                    for k, v in self._values.items()]

    @staticmethod
    def _parse_key(key: str) -> Dict[str, str]:
        parts: Dict[str, str] = {}
        for item in key.split("&"):
            if "=" in item:
                k, v = item.split("=", 1)
                parts[k] = v
        return parts


class Gauge(Metric):
    def __init__(self, name: str, description: str,
                 labels: Optional[Dict[str, str]] = None,
                 unit: str = "") -> None:
        super().__init__(name, description, labels, unit)
        self._values: Dict[str, float] = {}

    def set(self, value: Number,
            labels: Optional[Dict[str, str]] = None) -> None:
        with self._lock:
            key = self._label_key(labels or {})
            self._values[key] = float(value)
            self.observe(self._name, float(value),
                         {**self._labels, **(labels or {})})

    def inc(self, value: Number = 1,
            labels: Optional[Dict[str, str]] = None) -> None:
        with self._lock:
            key = self._label_key(labels or {})
            self._values[key] = self._values.get(key, 0.0) + value

    def dec(self, value: Number = 1,
            labels: Optional[Dict[str, str]] = None) -> None:
        with self._lock:
            key = self._label_key(labels or {})
            self._values[key] = self._values.get(key, 0.0) - value

    def get(self, labels: Optional[Dict[str, str]] = None) -> float:
        with self._lock:
            return self._values.get(self._label_key(labels or {}), 0.0)

    def collect(self) -> List[Tuple[str, float, Dict[str, str]]]:
        with self._lock:
            return [(self._name, v, {**self._labels, **self._parse_key(k)})
                    for k, v in self._values.items()]

    @staticmethod
    def _parse_key(key: str) -> Dict[str, str]:
        parts: Dict[str, str] = {}
        for item in key.split("&"):
            if "=" in item:
                k, v = item.split("=", 1)
                parts[k] = v
        return parts


class Histogram(Metric):
    def __init__(self, name: str, description: str,
                 buckets: Optional[Sequence[float]] = None,
                 labels: Optional[Dict[str, str]] = None,
                 unit: str = "") -> None:
        super().__init__(name, description, labels, unit)
        self._buckets: List[float] = sorted(buckets or [
            0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0,
        ])
        self._counts: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self._sums: Dict[str, float] = defaultdict(float)
        self._total_counts: Dict[str, float] = defaultdict(float)

    @property
    def buckets(self) -> List[float]:
        return list(self._buckets)

    def observe(self, value: Number,
                labels: Optional[Dict[str, str]] = None) -> None:
        with self._lock:
            key = self._label_key(labels or {})
            self._sums[key] += float(value)
            self._total_counts[key] += 1.0
            for b in self._buckets:
                if float(value) <= b:
                    self._counts[key][str(b)] += 1.0
            self.observe(self._name, float(value),
                         {**self._labels, **(labels or {})})

    def collect(self) -> List[Tuple[str, float, Dict[str, str]]]:
        results: List[Tuple[str, float, Dict[str, str]]] = []
        with self._lock:
            for key in list(self._values_keys()):
                base_labels = {**self._labels, **self._parse_key(key)}
                for bucket in self._buckets:
                    bucket_key = str(bucket)
                    count = self._counts.get(key, {}).get(bucket_key, 0.0)
                    results.append((f"{self._name}_bucket", count,
                                    {**base_labels, "le": str(bucket)}))
                results.append((f"{self._name}_bucket",
                                self._total_counts.get(key, 0.0),
                                {**base_labels, "le": "+Inf"}))
                results.append((f"{self._name}_count",
                                self._total_counts.get(key, 0.0),
                                base_labels.copy()))
                results.append((f"{self._name}_sum",
                                self._sums.get(key, 0.0),
                                base_labels.copy()))
        return results

    def _values_keys(self) -> set:
        keys: set = set()
        keys.update(self._sums.keys())
        keys.update(self._total_counts.keys())
        for c in self._counts:
            keys.add(c)
        return keys

    def percentile(self, p: float, labels: Optional[Dict[str, str]] = None) -> float:
        with self._lock:
            key = self._label_key(labels or {})
            count = self._total_counts.get(key, 0.0)
            if count == 0:
                return 0.0
            target = count * p / 100.0
            cumulative = 0.0
            for bucket in sorted(self._buckets):
                bucket_key = str(bucket)
                cumulative += self._counts.get(key, {}).get(bucket_key, 0.0)
                if cumulative >= target:
                    return bucket
            return self._buckets[-1] if self._buckets else 0.0

    @staticmethod
    def _parse_key(key: str) -> Dict[str, str]:
        parts: Dict[str, str] = {}
        for item in key.split("&"):
            if "=" in item:
                k, v = item.split("=", 1)
                parts[k] = v
        return parts


class MetricsRegistry:
    def __init__(self) -> None:
        self._counters: Dict[str, Counter] = {}
        self._gauges: Dict[str, Gauge] = {}
        self._histograms: Dict[str, Histogram] = {}
        self._lock = threading.Lock()

    def counter(self, name: str, description: str,
                labels: Optional[Dict[str, str]] = None,
                unit: str = "") -> Counter:
        with self._lock:
            if name not in self._counters:
                self._counters[name] = Counter(name, description, labels, unit)
            return self._counters[name]

    def gauge(self, name: str, description: str,
              labels: Optional[Dict[str, str]] = None,
              unit: str = "") -> Gauge:
        with self._lock:
            if name not in self._gauges:
                self._gauges[name] = Gauge(name, description, labels, unit)
            return self._gauges[name]

    def histogram(self, name: str, description: str,
                  buckets: Optional[Sequence[float]] = None,
                  labels: Optional[Dict[str, str]] = None,
                  unit: str = "") -> Histogram:
        with self._lock:
            if name not in self._histograms:
                self._histograms[name] = Histogram(
                    name, description, buckets, labels, unit)
            return self._histograms[name]

    def render_prometheus(self) -> str:
        lines: List[str] = []
        with self._lock:
            for name, counter in self._counters.items():
                lines.append(f"# HELP {name} {counter.description}")
                lines.append(f"# TYPE {name} counter")
                for metric_name, value, labels in counter.collect():
                    lines.append(self._format_metric(metric_name, value, labels))
            for name, gauge in self._gauges.items():
                lines.append(f"# HELP {name} {gauge.description}")
                lines.append(f"# TYPE {name} gauge")
                for metric_name, value, labels in gauge.collect():
                    lines.append(self._format_metric(metric_name, value, labels))
            for name, histogram in self._histograms.items():
                lines.append(f"# HELP {name} {histogram.description}")
                lines.append(f"# TYPE {name} histogram")
                for metric_name, value, labels in histogram.collect():
                    lines.append(self._format_metric(metric_name, value, labels))
        return "\n".join(lines) + "\n"

    @staticmethod
    def _format_metric(name: str, value: float,
                       labels: Dict[str, str]) -> str:
        if labels:
            label_parts = ",".join(
                f'{k}="{v}"' for k, v in sorted(labels.items())
            )
            return f"{name}{{{label_parts}}} {value}"
        return f"{name} {value}"

    def get_all_metrics(self) -> Dict[str, Any]:
        result: Dict[str, Any] = {}
        with self._lock:
            for name, counter in self._counters.items():
                collected = counter.collect()
                if collected:
                    result[name] = collected[0][1]
            for name, gauge in self._gauges.items():
                collected = gauge.collect()
                if collected:
                    result[name] = collected[0][1]
            for name, histogram in self._histograms.items():
                collected = histogram.collect()
                count_vals = [x for x in collected if x[0].endswith("_count")]
                sum_vals = [x for x in collected if x[0].endswith("_sum")]
                result[name] = {
                    "count": count_vals[0][1] if count_vals else 0,
                    "sum": sum_vals[0][1] if sum_vals else 0,
                }
        return result

    def list_metric_names(self) -> List[str]:
        with self._lock:
            return list(self._counters.keys()) + list(self._gauges.keys()) + \
                   list(self._histograms.keys())

    def clear(self) -> None:
        with self._lock:
            self._counters.clear()
            self._gauges.clear()
            self._histograms.clear()


_default_registry = MetricsRegistry()


def get_default_registry() -> MetricsRegistry:
    return _default_registry
