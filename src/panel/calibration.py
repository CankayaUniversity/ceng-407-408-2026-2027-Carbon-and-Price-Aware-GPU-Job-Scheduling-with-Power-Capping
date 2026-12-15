"""Measured prompt ranges and batch sizes for the saved PC-1 profiler.

Snapshot of measured (non-warm-up) requests; defaults are rounded medians.
Recompute and review this snapshot when replacing the calibrated model.
"""
import hashlib
import json

CALIBRATION_SOURCE = 'test/shelly-plug-test/data/raw/requests/llm_requests.csv'
CALIBRATION_SOURCE_SHA256 = '33dcb1ac1b30d97cbdf97ff1c740cf279e942c366a14ff41003404c5fac7d7b0'
CALIBRATION_MODEL_SHA256 = 'a805307d10294df6ca44c3cde366701206cc4b97018021467548f040b8f91935'
# Hashes use normalized UTF-8 source text and canonical model JSON, respectively.
# task: (minimum, maximum, rounded median, measured request count)
MEASURED_INPUTS = {'classify': (133, 549, 270, 8640), 'summarize': (354, 1200, 513, 2160), 'synth': (74, 87, 77, 576)}
CALIBRATION_RUNS_SOURCE = 'test/shelly-plug-test/data/raw/requests/llm_request_runs.csv'
CALIBRATION_RUNS_SHA256 = '7052eb33adb666a5d711b37e9eb5422c133a94708cf3332b9db49d746ec72fe4'
MEASURED_BATCH_SIZES = {'classify': 480, 'summarize': 120, 'synth': 32}
CALIBRATION_FIELDS = (
    "measured_prompt_min", "measured_prompt_max", "prompt_outside_measured_range",
    "calibration_requests", "calibration_source", "calibration_source_sha256",
    "measured_batch_size", "batch_size_differs_from_measurement",
    "calibration_runs_source", "calibration_runs_sha256",
)


def validate_calibration(model):
    payload = json.dumps(model, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(payload).hexdigest() != CALIBRATION_MODEL_SHA256:
        raise ValueError("Measured prompt ranges do not match this profiler model. Update the calibration snapshot.")


def default_prompt(task):
    return MEASURED_INPUTS[task][2]


def calibration_metadata(task, prompt, request_count):
    low, high, _, count = MEASURED_INPUTS[task]
    batch = MEASURED_BATCH_SIZES[task]
    return dict(measured_prompt_min=low, measured_prompt_max=high,
                prompt_outside_measured_range=not low <= prompt <= high,
                calibration_requests=count, calibration_source=CALIBRATION_SOURCE,
                calibration_source_sha256=CALIBRATION_SOURCE_SHA256,
                measured_batch_size=batch, batch_size_differs_from_measurement=request_count != batch,
                calibration_runs_source=CALIBRATION_RUNS_SOURCE,
                calibration_runs_sha256=CALIBRATION_RUNS_SHA256)


def calibration_export(metadata):
    return {key: metadata[key] for key in CALIBRATION_FIELDS}


def extrapolation_message(prompt, metadata, label):
    return (f"{label} of {prompt:,} tokens is outside the measured range for this task "
            f"({metadata['measured_prompt_min']:,}–{metadata['measured_prompt_max']:,}). "
            "Runtime and energy estimates rely on extrapolation and may be less reliable.")


def batch_size_message(request_count, metadata, label):
    return (f"{label} of {request_count:,} requests differs from the measured batch size "
            f"({metadata['measured_batch_size']:,} requests). Estimates at other batch sizes "
            "have not been independently validated.")
