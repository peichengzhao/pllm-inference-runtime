from __future__ import annotations

import ctypes
import json
import os
import sys
import threading
import urllib.request

import bpy


PROFILES = {
    "quick": {
        "resolution": (1280, 720),
        "samples": 64,
        "bounces": 6,
        "volume_bounces": 2,
        "vram_reserve_gib": 0,
    },
    "demo": {
        "resolution": (1920, 1080),
        "samples": 1024,
        "bounces": 8,
        "volume_bounces": 2,
        "vram_reserve_gib": 30,
    },
    "stress": {
        "resolution": (2560, 1440),
        "samples": 1024,
        "bounces": 16,
        "volume_bounces": 8,
        "vram_reserve_gib": 30,
    },
}


_CUDA_RESERVATION: tuple[ctypes.CDLL, ctypes.c_void_p, ctypes.c_uint64] | None = None


def _cuda_check(code: int, operation: str) -> None:
    if code != 0:
        raise RuntimeError(f"{operation} failed with CUDA error {code}")


def pllm_action(action: str) -> None:
    api_base = os.environ["PLLM_API_BASE"].rstrip("/")
    timeout_seconds = float(os.environ["PLLM_ACTION_TIMEOUT_SECONDS"])
    if timeout_seconds <= 0:
        raise ValueError("PLLM_ACTION_TIMEOUT_SECONDS must be positive")
    request = urllib.request.Request(
        f"{api_base}/api/v1/actions",
        data=json.dumps({"action": action, "level": 1}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
        if response.status != 200:
            raise RuntimeError(f"PLLM {action} returned HTTP {response.status}")
        payload = json.load(response)
    print(f"PLLM_RENDER_ACTION={action} state={payload.get('state')}")


def release_render_vram(_scene: bpy.types.Scene) -> None:
    global _CUDA_RESERVATION
    if _CUDA_RESERVATION is None:
        return
    cuda, context, pointer = _CUDA_RESERVATION
    _CUDA_RESERVATION = None
    _cuda_check(cuda.cuCtxPushCurrent_v2(context), "cuCtxPushCurrent")
    try:
        _cuda_check(cuda.cuMemFree_v2(pointer), "cuMemFree")
    finally:
        popped = ctypes.c_void_p()
        cuda.cuCtxPopCurrent_v2(ctypes.byref(popped))
        cuda.cuCtxDestroy_v2(context)
    print("PLLM_RENDER_VRAM_RELEASED=1")
    threading.Thread(
        target=pllm_action,
        args=("wake",),
        name="pllm-render-wake",
        daemon=True,
    ).start()


def reserve_render_vram(scene: bpy.types.Scene) -> None:
    global _CUDA_RESERVATION
    release_render_vram(scene)
    reserve_gib = int(scene.get("pllm_vram_reserve_gib", 0))
    if reserve_gib <= 0:
        return
    pllm_action("hibernate")
    cuda = ctypes.CDLL("libcuda.so.1")
    device = ctypes.c_int()
    context = ctypes.c_void_p()
    pointer = ctypes.c_uint64()
    _cuda_check(cuda.cuInit(0), "cuInit")
    _cuda_check(cuda.cuDeviceGet(ctypes.byref(device), 0), "cuDeviceGet")
    _cuda_check(cuda.cuCtxCreate_v2(ctypes.byref(context), 0, device), "cuCtxCreate")
    try:
        _cuda_check(
            cuda.cuMemAlloc_v2(
                ctypes.byref(pointer), ctypes.c_size_t(reserve_gib * 1024**3)
            ),
            "cuMemAlloc",
        )
        popped = ctypes.c_void_p()
        _cuda_check(cuda.cuCtxPopCurrent_v2(ctypes.byref(popped)), "cuCtxPopCurrent")
    except Exception:
        cuda.cuCtxDestroy_v2(context)
        raise
    _CUDA_RESERVATION = (cuda, context, pointer)
    print(f"PLLM_RENDER_VRAM_RESERVED={reserve_gib}GiB")


def register_handlers() -> None:
    for handlers, callback in (
        (bpy.app.handlers.render_init, reserve_render_vram),
        (bpy.app.handlers.render_complete, release_render_vram),
        (bpy.app.handlers.render_cancel, release_render_vram),
    ):
        for existing in tuple(handlers):
            if getattr(existing, "__name__", "") == callback.__name__:
                handlers.remove(existing)
        handlers.append(callback)


def requested_profile() -> str:
    if "--" not in sys.argv:
        return "demo"
    arguments = sys.argv[sys.argv.index("--") + 1 :]
    return arguments[0] if arguments else "demo"


def apply_profile(name: str) -> None:
    if name not in PROFILES:
        raise ValueError(f"unknown render profile: {name}")
    profile = PROFILES[name]
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "GPU"
    cycles = bpy.context.preferences.addons["cycles"].preferences
    cycles.compute_device_type = "OPTIX"
    cycles.get_devices()
    for device in cycles.devices:
        device.use = device.type == "OPTIX"
    scene.render.resolution_x, scene.render.resolution_y = profile["resolution"]
    scene.render.resolution_percentage = 100
    bpy.context.preferences.view.render_display_type = "AREA"
    scene.cycles.samples = profile["samples"]
    scene.cycles.max_bounces = profile["bounces"]
    scene.cycles.volume_bounces = profile["volume_bounces"]
    reserve_override = os.getenv("PLLM_BLENDER_VRAM_GIB")
    scene["pllm_vram_reserve_gib"] = int(
        reserve_override if reserve_override is not None else profile["vram_reserve_gib"]
    )
    scene["pllm_demo_profile"] = name
    scene.render.filepath = f"//renders/pllm-{name}.png"
    print(
        "PLLM_RENDER_PROFILE="
        f"{name} {scene.render.resolution_x}x{scene.render.resolution_y} "
        f"samples={scene.cycles.samples}"
    )


register_handlers()
apply_profile(requested_profile())
