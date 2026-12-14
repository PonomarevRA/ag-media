"""Identify optional torch backends inside model workers, never at server import."""
import os
import platform

ERRORS = (RuntimeError, ValueError, TypeError, AttributeError, IndexError, AssertionError, OSError)


def torch_devices(torch, *, verify=False):
    """Inventory the visible devices. A missing driver disables just that backend."""
    devices = {}
    if os.getenv("AG_MEDIA_PILOT_DEVICE", "auto") != "auto":
        return devices
    for name in ("mps", "cuda", "xpu"):
        try:
            api = getattr(torch.backends if name == "mps" else torch, name, None)
            if api is None or not api.is_available():
                continue
            if name == "mps":
                labels = [(name, platform.machine())]
            else:
                labels = [(f"{name}:{i}", api.get_device_name(i)) for i in range(api.device_count())]
            for address, label in labels:
                try:
                    if verify:
                        sample = torch.ones((2, 2), device=address)
                        if (sample @ sample).sum().item() != 8:
                            continue
                    backend = "rocm" if name == "cuda" and getattr(torch.version, "hip", None) else name
                    devices[address] = {"name": label, "backend": backend}
                except ERRORS:
                    continue
        except ERRORS:
            continue
    return devices


def resolve(choice, devices):
    """Allow only known device names or an explicit visible index, never arbitrary strings."""
    base = choice.removesuffix("-hybrid") if isinstance(choice, str) else ""
    if base in {"cuda", "xpu"}:
        base += ":0"
    if base == "rocm" or base.startswith("rocm:"):
        base = "cuda:" + (base.partition(":")[2] or "0")
        if devices.get(base, {}).get("backend") != "rocm":
            return None
    return base if base in devices else None
