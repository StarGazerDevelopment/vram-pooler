"""
Real cross-platform hardware discovery.

Uses psutil when available, otherwise falls back to stdlib/OS-specific APIs so
the tool still works on a bare Python install.  Integrated GPUs are flagged so
their shared memory is never double-counted as extra VRAM.
"""

from __future__ import annotations

import ctypes
import os
import platform
import re
import shutil
import subprocess

try:  # optional dependency
    import psutil  # type: ignore
except Exception:  # pragma: no cover - optional
    psutil = None

_INTEGRATED_RE = re.compile(
    r"(integrated|uhd graphics|iris|radeon\s*\(tm\)\s*graphics|radeon graphics|"
    r"vega \d+ graphics|microsoft basic display|llvmpipe)",
    re.IGNORECASE,
)


def get_system_memory() -> dict:
    """Return system RAM totals in GiB."""
    if psutil is not None:
        mem = psutil.virtual_memory()
        return {
            "total_gb": round(mem.total / (1024 ** 3), 2),
            "available_gb": round(mem.available / (1024 ** 3), 2),
            "percent": mem.percent,
        }

    if platform.system() == "Windows":
        class _MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = _MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            total = status.ullTotalPhys / (1024 ** 3)
            avail = status.ullAvailPhys / (1024 ** 3)
            return {
                "total_gb": round(total, 2),
                "available_gb": round(avail, 2),
                "percent": round(status.dwMemoryLoad, 1),
            }

    if os.path.exists("/proc/meminfo"):
        info = {}
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.split(":")
                if len(parts) == 2:
                    info[parts[0].strip()] = parts[1].strip()
        total_kb = int(info.get("MemTotal", "0").split()[0])
        avail_kb = int(info.get("MemAvailable", info.get("MemFree", "0")).split()[0])
        total = total_kb / (1024 ** 2)
        avail = avail_kb / (1024 ** 2)
        percent = round((1 - avail / total) * 100, 1) if total > 0 else 0.0
        return {"total_gb": round(total, 2), "available_gb": round(avail, 2), "percent": percent}

    return {"total_gb": 0.0, "available_gb": 0.0, "percent": 100.0}


def get_cpu_info() -> dict:
    name = platform.processor() or platform.machine() or "Unknown CPU"
    if platform.system() == "Windows":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            ) as key:
                value, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                if value:
                    name = str(value).strip()
        except Exception:
            pass
    elif os.path.exists("/proc/cpuinfo"):
        try:
            with open("/proc/cpuinfo", "r", encoding="utf-8") as fh:
                for line in fh:
                    if line.lower().startswith("model name"):
                        name = line.split(":", 1)[1].strip()
                        break
        except Exception:
            pass
    logical = os.cpu_count() or 0
    physical = logical
    if psutil is not None:
        try:
            physical = psutil.cpu_count(logical=False) or logical
        except Exception:
            physical = logical
    elif logical > 2:
        # Conservative SMT assumption when psutil is unavailable.
        physical = max(1, logical // 2)
    return {
        "name": name,
        "physical_cores": physical,
        "logical_cores": logical,
        "architecture": platform.machine() or "",
        "platform": platform.system(),
    }


def _windows_registry_gpus() -> list:
    gpus = []
    try:
        import winreg

        base = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, base) as root:
            index = 0
            while True:
                try:
                    sub_name = winreg.EnumKey(root, index)
                    index += 1
                except OSError:
                    break
                if not sub_name.isdigit():
                    continue
                try:
                    with winreg.OpenKey(root, sub_name) as sub:
                        desc = _reg_value(sub, "DriverDesc")
                        if not desc or "basic display" in str(desc).lower():
                            continue
                        vendor = _reg_value(sub, "ProviderName") or ""
                        vram_bytes = _reg_value(sub, "HardwareInformation.qwMemorySize")
                        if vram_bytes is None:
                            vram_bytes = _reg_value(sub, "HardwareInformation.MemorySize")
                        vram_gb = 0.0
                        if isinstance(vram_bytes, int) and vram_bytes > 0:
                            vram_gb = round(vram_bytes / (1024 ** 3), 2)
                        desc_str = str(desc).strip()
                        integrated = bool(_INTEGRATED_RE.search(desc_str))
                        gpus.append(
                            {
                                "vendor": _vendor_from_name(desc_str) or str(vendor).strip(),
                                "name": desc_str,
                                "vram_total_gb": vram_gb,
                                "vram_free_gb": vram_gb,
                                "integrated": integrated,
                                "source": "windows-registry",
                            }
                        )
                except Exception:
                    continue
    except Exception:
        pass
    return gpus


def _reg_value(key, name):
    try:
        import winreg

        value, _ = winreg.QueryValueEx(key, name)
        return value
    except Exception:
        return None


def _vendor_from_name(name: str) -> str:
    low = name.lower()
    if "nvidia" in low or "geforce" in low or "rtx" in low or "gtx" in low:
        return "NVIDIA"
    if "amd" in low or "radeon" in low:
        return "AMD"
    if "intel" in low:
        return "Intel"
    if "apple" in low:
        return "Apple"
    return "Unknown"


def _nvidia_smi_gpus() -> list:
    if not shutil.which("nvidia-smi"):
        return []
    gpus = []
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if res.returncode == 0:
            for line in res.stdout.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 3:
                    gpus.append(
                        {
                            "vendor": "NVIDIA",
                            "name": parts[0],
                            "vram_total_gb": round(float(parts[1]) / 1024, 2),
                            "vram_free_gb": round(float(parts[2]) / 1024, 2),
                            "integrated": False,
                            "source": "nvidia-smi",
                        }
                    )
    except Exception:
        pass
    return gpus


def _linux_gpus() -> list:
    gpus = []
    drm = "/sys/class/drm"
    if os.path.isdir(drm):
        for entry in sorted(os.listdir(drm)):
            card = os.path.join(drm, entry, "device")
            if not os.path.isdir(card):
                continue
            vendor_id = None
            try:
                with open(os.path.join(card, "vendor"), "r", encoding="utf-8") as fh:
                    vendor_id = fh.read().strip()
            except Exception:
                pass
            if not vendor_id:
                continue
            vendor = {"0x10de": "NVIDIA", "0x1002": "AMD", "0x8086": "Intel"}.get(
                vendor_id, vendor_id
            )
            vram = 0.0
            try:
                with open(os.path.join(card, "mem_info_vram_total"), "r", encoding="utf-8") as fh:
                    vram = round(int(fh.read().strip()) / (1024 ** 3), 2)
            except Exception:
                pass
            gpus.append(
                {
                    "vendor": vendor,
                    "name": f"{vendor} GPU ({entry})",
                    "vram_total_gb": vram,
                    "vram_free_gb": vram,
                    "integrated": vram == 0.0,
                    "source": "linux-sysfs",
                }
            )
    return gpus


def detect_gpus() -> list:
    """Return real GPU adapters.  An empty list means CPU-only."""
    gpus = _nvidia_smi_gpus()
    seen = {(g["name"], g.get("source")) for g in gpus}

    system = platform.system()
    if system == "Windows":
        for g in _windows_registry_gpus():
            # Skip the NVIDIA adapter already reported with live free-memory data.
            if any(n == g["name"] for n, _ in seen):
                continue
            gpus.append(g)
    elif system == "Linux":
        for g in _linux_gpus():
            if any(n == g["name"] for n, _ in seen):
                continue
            gpus.append(g)
    elif system == "Darwin":
        # Apple Silicon unified memory is reported via system RAM; no discrete VRAM.
        pass

    return gpus


def inspect_hardware() -> dict:
    return {
        "system": get_system_memory(),
        "cpu": get_cpu_info(),
        "gpus": detect_gpus(),
    }
