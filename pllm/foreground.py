from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import time
from pathlib import Path

from .models import ForegroundApp


class ForegroundProvider:
    """Read the active GNOME window without requiring compositor privileges."""

    def __init__(self, fallback_file: str = "") -> None:
        env_file = os.getenv("PLLM_FOREGROUND_FILE", fallback_file)
        self.fallback_file = Path(env_file).expanduser() if env_file else None
        self._bus = None
        self._interface = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._last_connect_attempt = 0.0

    def get(self) -> ForegroundApp:
        file_value = self._from_file()
        if file_value is not None:
            return file_value
        dbus_value = self._from_dbus()
        if dbus_value.available:
            return dbus_value
        return self._from_x11()

    def _from_file(self) -> ForegroundApp | None:
        if self.fallback_file is None or not self.fallback_file.exists():
            return None
        try:
            data = json.loads(self.fallback_file.read_text(encoding="utf-8"))
            return ForegroundApp(
                pid=int(data.get("pid", 0)),
                app_id=str(data.get("app_id", "")),
                title=str(data.get("title", "")),
                wm_class=str(data.get("wm_class", "")),
                available=True,
            )
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            return None

    def _from_dbus(self) -> ForegroundApp:
        if self._interface is None and not self._connect_dbus():
            return ForegroundApp()
        try:
            assert self._loop is not None
            pid, app_id, title, wm_class = self._loop.run_until_complete(
                self._interface.call_get_active()
            )
            return ForegroundApp(
                pid=int(pid),
                app_id=str(app_id),
                title=str(title),
                wm_class=str(wm_class),
                available=True,
            )
        except Exception:
            self._reset_dbus()
            return ForegroundApp()

    def _connect_dbus(self) -> bool:
        now = time.monotonic()
        if now - self._last_connect_attempt < 30.0:
            return False
        self._last_connect_attempt = now
        try:
            from dbus_next import BusType
            from dbus_next.aio import MessageBus

            self._loop = asyncio.new_event_loop()

            async def connect_bus():
                return await MessageBus(bus_type=BusType.SESSION).connect()

            self._bus = self._loop.run_until_complete(connect_bus())
            introspection = self._loop.run_until_complete(
                self._bus.introspect(
                    "org.pllm.Foreground", "/org/pllm/Foreground"
                )
            )
            proxy = self._bus.get_proxy_object(
                "org.pllm.Foreground", "/org/pllm/Foreground", introspection
            )
            self._interface = proxy.get_interface("org.pllm.Foreground")
            return True
        except Exception:
            self._reset_dbus()
            return False

    def _reset_dbus(self) -> None:
        if self._bus is not None:
            try:
                self._bus.disconnect()
            except Exception:
                pass
        self._interface = None
        self._bus = None
        if self._loop is not None and not self._loop.is_running():
            self._loop.close()
        self._loop = None

    def _from_x11(self) -> ForegroundApp:
        if not os.getenv("DISPLAY"):
            return ForegroundApp()
        try:
            root = subprocess.run(
                ["xprop", "-root", "_NET_ACTIVE_WINDOW"],
                check=True,
                capture_output=True,
                text=True,
                timeout=0.5,
            ).stdout
            window_match = re.search(r"window id # (0x[0-9a-fA-F]+)", root)
            if window_match is None:
                return ForegroundApp()
            if window_match.group(1) == "0x0":
                return ForegroundApp(available=True)
            details = subprocess.run(
                [
                    "xprop",
                    "-id",
                    window_match.group(1),
                    "_NET_WM_PID",
                    "_NET_WM_NAME",
                    "WM_CLASS",
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=0.5,
            ).stdout
            pid_match = re.search(r"_NET_WM_PID[^=]*=\s*(\d+)", details)
            title_match = re.search(r'_NET_WM_NAME[^=]*=\s*"(.*)"', details)
            class_line = next(
                (line for line in details.splitlines() if line.startswith("WM_CLASS")),
                "",
            )
            class_values = re.findall(r'"([^"]*)"', class_line)
            wm_class = class_values[-1] if class_values else ""
            return ForegroundApp(
                pid=int(pid_match.group(1)) if pid_match else 0,
                app_id=f"{wm_class}.desktop" if wm_class else "",
                title=title_match.group(1) if title_match else "",
                wm_class=wm_class,
                available=True,
            )
        except (OSError, subprocess.SubprocessError, ValueError):
            return ForegroundApp()
