import threading
import time

import pytest

from plugins.event_bus import EventBus, Event


class TestEvent:
    def test_event_creation(self):
        event = Event(type="test_event", data={"key": "value"}, sender="plugin_a")
        assert event.type == "test_event"
        assert event.data == {"key": "value"}
        assert event.sender == "plugin_a"
        assert len(event.id) == 32

    def test_event_defaults(self):
        event = Event(type="simple")
        assert event.data is None
        assert event.sender is None
        assert event.id is not None

    def test_event_repr(self):
        event = Event(type="test", data=42, sender="plugin")
        r = repr(event)
        assert "test" in r
        assert "plugin" in r


class TestEventBus:
    @pytest.fixture
    def bus(self):
        return EventBus()

    def test_subscribe_and_publish(self, bus):
        received = []

        def handler(event):
            received.append(event)

        bus.subscribe("test_event", handler)
        bus.publish(Event(type="test_event", data=42))
        assert len(received) == 1
        assert received[0].data == 42

    def test_publish_sync(self, bus):
        received = []

        def handler(event):
            received.append(event)

        bus.subscribe("test", handler)
        event = bus.publish_sync("test", data="hello")
        assert len(received) == 1
        assert event.data == "hello"

    def test_wildcard_subscriber(self, bus):
        received = []

        def handler(event):
            received.append(event.type)

        bus.subscribe_all(handler)
        bus.publish(Event(type="type_a"))
        bus.publish(Event(type="type_b"))
        assert set(received) == {"type_a", "type_b"}

    def test_unsubscribe(self, bus):
        received = []

        def handler(event):
            received.append(event)

        bus.subscribe("test", handler)
        bus.unsubscribe("test", handler)
        bus.publish(Event(type="test"))
        assert len(received) == 0

    def test_unsubscribe_wildcard(self, bus):
        received = []

        def handler(event):
            received.append(event)

        bus.subscribe_all(handler)
        bus.unsubscribe("*", handler)
        bus.publish(Event(type="test"))
        assert len(received) == 0

    def test_handler_exception_does_not_crash(self, bus):
        def failing_handler(event):
            raise ValueError("handler failed")

        def good_handler(event):
            good_handler.called = True

        good_handler.called = False
        bus.subscribe("test", failing_handler)
        bus.subscribe("test", good_handler)
        bus.publish(Event(type="test"))
        assert good_handler.called is True

    def test_async_handler(self, bus):
        results = []

        def async_handler(event):
            time.sleep(0.05)
            results.append(event.data)

        bus.subscribe("async_test", async_handler, async_=True)
        bus.publish(Event(type="async_test", data="done"))
        assert len(results) == 0
        time.sleep(0.2)
        assert len(results) == 1
        assert results[0] == "done"

    def test_async_wildcard(self, bus):
        results = []

        def handler(event):
            results.append(event.type)

        bus.subscribe_all(handler, async_=True)
        bus.publish(Event(type="any_event"))
        time.sleep(0.15)
        assert "any_event" in results

    def test_get_history(self, bus):
        bus.publish_sync("ev1", data=1)
        bus.publish_sync("ev2", data=2)
        bus.publish_sync("ev1", data=3)
        history = bus.get_history()
        assert len(history) == 3

    def test_get_history_filtered(self, bus):
        bus.publish_sync("a", data=1)
        bus.publish_sync("b", data=2)
        bus.publish_sync("a", data=3)
        filtered = bus.get_history(event_type="a")
        assert len(filtered) == 2

    def test_get_history_limit(self, bus):
        for i in range(10):
            bus.publish_sync("ev", data=i)
        limited = bus.get_history(limit=3)
        assert len(limited) == 3
        assert limited[-1].data == 9

    def test_history_limit_enforcement(self, bus):
        bus.set_history_limit(5)
        for i in range(10):
            bus.publish_sync("ev", data=i)
        assert len(bus.get_history()) == 5

    def test_subscriber_count(self, bus):
        assert bus.subscriber_count() == 0

        def h1(event):
            pass

        def h2(event):
            pass

        bus.subscribe("a", h1)
        bus.subscribe("b", h2)
        bus.subscribe_all(h1)
        assert bus.subscriber_count() == 3
        assert bus.subscriber_count("a") == 1
        assert bus.subscriber_count("*") == 1

    def test_clear(self, bus):
        def handler(event):
            pass

        bus.subscribe("test", handler)
        bus.publish_sync("test")
        bus.clear()
        assert bus.subscriber_count() == 0
        assert bus.get_history() == []

    def test_sender_assignment(self, bus):
        received = []

        def handler(event):
            received.append(event.sender)

        bus.subscribe("test", handler)
        bus.publish(Event(type="test"), sender="explicit_sender")
        assert received[0] == "explicit_sender"

    def test_publish_without_sender(self, bus):
        event = Event(type="test")
        bus.publish(event)
        assert event.sender is None

    def test_multiple_subscribers_same_event(self, bus):
        results = []

        def h1(event):
            results.append("h1")

        def h2(event):
            results.append("h2")

        bus.subscribe("multi", h1)
        bus.subscribe("multi", h2)
        bus.publish(Event(type="multi"))
        assert len(results) == 2
        assert "h1" in results
        assert "h2" in results

    def test_async_handler_exception_logged(self, bus):
        def failing_async(event):
            raise ValueError("async fail")

        bus.subscribe("test", failing_async, async_=True)
        bus.publish(Event(type="test"))
        time.sleep(0.1)
