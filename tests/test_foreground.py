from __future__ import annotations

import subprocess

from pllm.foreground import ForegroundProvider
from pllm.models import ForegroundApp


class FakeInterface:
    async def call_get_active(self):
        return 4242, "org.blender.Blender.desktop", "PLLM Demo", "Blender"


class FakeProxy:
    def get_interface(self, name: str):
        assert name == "org.pllm.Foreground"
        return FakeInterface()


class FakeBus:
    async def introspect(self, bus_name: str, object_path: str):
        assert bus_name == "org.pllm.Foreground"
        assert object_path == "/org/pllm/Foreground"
        return object()

    def get_proxy_object(self, bus_name: str, object_path: str, introspection):
        return FakeProxy()

    def disconnect(self) -> None:
        pass


class FakeMessageBus:
    def __init__(self, *, bus_type):
        self.bus_type = bus_type

    async def connect(self):
        return FakeBus()


def test_foreground_provider_uses_async_dbus_proxy(monkeypatch) -> None:
    monkeypatch.setattr("dbus_next.aio.MessageBus", FakeMessageBus)

    foreground = ForegroundProvider().get()

    assert foreground.available is True
    assert foreground.pid == 4242
    assert foreground.app_id == "org.blender.Blender.desktop"
    assert foreground.wm_class == "Blender"


def test_foreground_provider_falls_back_to_x11(monkeypatch) -> None:
    provider = ForegroundProvider()
    monkeypatch.setenv("DISPLAY", ":10")
    monkeypatch.setattr(provider, "_from_dbus", lambda: ForegroundApp())
    outputs = iter(
        [
            "_NET_ACTIVE_WINDOW(WINDOW): window id # 0x2a00003\n",
            '_NET_WM_PID(CARDINAL) = 4242\n'
            '_NET_WM_NAME(UTF8_STRING) = "PLLM Demo - Blender"\n'
            'WM_CLASS(STRING) = "blender", "Blender"\n',
        ]
    )

    def fake_run(*_args, **_kwargs):
        return subprocess.CompletedProcess([], 0, stdout=next(outputs))

    monkeypatch.setattr(subprocess, "run", fake_run)

    foreground = provider.get()

    assert foreground.available is True
    assert foreground.pid == 4242
    assert foreground.app_id == "Blender.desktop"
    assert foreground.title == "PLLM Demo - Blender"
    assert foreground.wm_class == "Blender"
