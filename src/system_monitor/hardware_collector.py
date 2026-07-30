"""Colector de métricas de hardware: CPU por núcleo (psutil) y GPU (pynvml)."""
import psutil
import time
from dataclasses import dataclass, field
from typing import List, Optional

try:
    import pynvml
    _NVML_AVAILABLE = True
except ImportError:
    _NVML_AVAILABLE = False


@dataclass
class HardwareSnapshot:
    timestamp: float
    cpu_per_core: List[float]
    cpu_total: float
    ram_percent: float
    gpu_util: Optional[float] = None
    gpu_mem_used_mb: Optional[float] = None
    gpu_mem_total_mb: Optional[float] = None
    gpu_temp_c: Optional[float] = None


class HardwareCollector:
    def __init__(self, gpu_device_id: int = 0):
        self.gpu_device_id = gpu_device_id
        self._nvml_handle = None
        if _NVML_AVAILABLE:
            try:
                pynvml.nvmlInit()
                self._nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_device_id)
            except Exception:
                self._nvml_handle = None

    def collect(self) -> HardwareSnapshot:
        cpu_per_core = psutil.cpu_percent(percpu=True)
        cpu_total = psutil.cpu_percent()
        ram_percent = psutil.virtual_memory().percent

        gpu_util = gpu_mem_used = gpu_mem_total = gpu_temp = None
        if self._nvml_handle is not None:
            try:
                util = pynvml.nvmlDeviceGetUtilizationRates(self._nvml_handle)
                mem = pynvml.nvmlDeviceGetMemoryInfo(self._nvml_handle)
                temp = pynvml.nvmlDeviceGetTemperature(self._nvml_handle, pynvml.NVML_TEMPERATURE_GPU)
                gpu_util = float(util.gpu)
                gpu_mem_used = mem.used / (1024 ** 2)
                gpu_mem_total = mem.total / (1024 ** 2)
                gpu_temp = float(temp)
            except Exception:
                pass

        return HardwareSnapshot(
            timestamp=time.time(), cpu_per_core=cpu_per_core, cpu_total=cpu_total,
            ram_percent=ram_percent, gpu_util=gpu_util, gpu_mem_used_mb=gpu_mem_used,
            gpu_mem_total_mb=gpu_mem_total, gpu_temp_c=gpu_temp
        )

    def shutdown(self):
        if _NVML_AVAILABLE and self._nvml_handle is not None:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass