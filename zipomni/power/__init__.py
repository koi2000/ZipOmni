"""ZipPower: unprivileged power/clock-aware scheduling for omni-modal serving.

Read-only NVML telemetry + scheduling/partitioning/precision decisions; never
locks clocks or changes power limits.
"""
from .telemetry import NVMLTelemetryMonitor, GPUSample, THROTTLE_BITS, decode_throttle, cuda_to_nvml_index
from .roofline import (GPUSpec, PowerModel, freq_balanced_split, pipeline_time, fit_power_model,
                       fit_tau_pmu, r2_mape)
from .governor import (ZipPowerGovernor, PowerAwareScheduler, StagePowerGate, FreqBalancedPP,
                       HeadroomGuard, PowerPrecisionPolicy, PrecisionPolicy, calibrate_gpus,
                       CalibrationResult, classify_stage, classify_by_arithmetic_intensity,
                       HIGH_PWR, LOW_PWR)

__all__ = [
    "NVMLTelemetryMonitor", "GPUSample", "THROTTLE_BITS", "decode_throttle", "cuda_to_nvml_index",
    "GPUSpec", "PowerModel", "freq_balanced_split", "pipeline_time", "fit_power_model",
    "fit_tau_pmu", "r2_mape",
    "ZipPowerGovernor", "PowerAwareScheduler", "StagePowerGate", "FreqBalancedPP", "HeadroomGuard",
    "PowerPrecisionPolicy", "PrecisionPolicy", "calibrate_gpus", "CalibrationResult",
    "classify_stage", "classify_by_arithmetic_intensity", "HIGH_PWR", "LOW_PWR",
]
