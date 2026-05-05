from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import struct
import time

import numpy as np
import serial

from main import (
    DEFAULT_DATASET_PATH,
    compute_regression_metrics,
    load_preproc_dataset,
    plot_predictions_vs_targets,
    split_dataset,
)

DEFAULT_RESULTS_ROOT = Path(__file__).with_name("results") / "stm32-uart"
DEFAULT_MODEL_METADATA_PATH = (
    Path(__file__).with_name("embedded-code")
    / ".ai"
    / "network_nitrogen_regressor_quant_int8.tflite_c_info.json"
)
DEFAULT_BAUDRATE = 115200
DEFAULT_TIMEOUT_SECONDS = 5.0
DEFAULT_STARTUP_DELAY_SECONDS = 2.0

REQUEST_MAGIC = b"INP0"
RESPONSE_MAGIC = b"OUT0"
RESPONSE_PAYLOAD_SIZE = 6


@dataclass(slots=True)
class QuantizedTensorInfo:
    name: str
    shape: tuple[int, ...]
    scale: float
    zero_point: int
    size_bytes: int


@dataclass(slots=True)
class ModelIoMetadata:
    input_tensor: QuantizedTensorInfo
    output_tensor: QuantizedTensorInfo


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Send dataset samples to the STM32 over UART, collect NN predictions, "
            "and evaluate the embedded inference results."
        )
    )
    parser.add_argument("--port", required=True, help="Serial port, for example /dev/ttyACM0.")
    parser.add_argument("--baudrate", type=int, default=DEFAULT_BAUDRATE)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SECONDS)
    parser.add_argument("--startup-delay", type=float, default=DEFAULT_STARTUP_DELAY_SECONDS)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_MODEL_METADATA_PATH)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument(
        "--split",
        choices=("train", "val", "test", "all"),
        default="test",
        help="Dataset partition to send to the board.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Optional maximum number of samples to evaluate from the selected split.",
    )
    return parser.parse_args()


def create_results_dir(results_root: Path) -> Path:
    timestamp = datetime.now()
    results_dir = results_root / timestamp.strftime("%d-%m") / timestamp.strftime("%H-%M")
    results_dir.mkdir(parents=True, exist_ok=True)
    return results_dir


def write_json(data: dict, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def load_model_io_metadata(metadata_path: Path) -> ModelIoMetadata:
    metadata = json.loads(metadata_path.read_text())
    networks = metadata.get("network_c_graphs", [])
    if not networks:
        raise ValueError(f"No network graph metadata found in {metadata_path}.")

    network = networks[0]
    original_inputs = network.get("original_inputs", [])
    original_outputs = network.get("original_outputs", [])
    if len(original_inputs) != 1 or len(original_outputs) != 1:
        raise ValueError("This evaluator supports only single-input single-output models.")

    return ModelIoMetadata(
        input_tensor=_parse_quantized_tensor_info(original_inputs[0]),
        output_tensor=_parse_quantized_tensor_info(original_outputs[0]),
    )


def _parse_quantized_tensor_info(node: dict) -> QuantizedTensorInfo:
    data_format = node["data_format"]
    scales = data_format.get("scale", [])
    zero_points = data_format.get("zero", [])
    shape = tuple(int(dim) for dim in node.get("shape", []))

    if len(scales) != 1 or len(zero_points) != 1:
        raise ValueError("Expected per-tensor uniform quantization metadata.")

    if not shape:
        raise ValueError("Tensor shape metadata is missing.")

    size_bits = int(data_format["size"])
    if size_bits != 8:
        raise ValueError(f"Only int8 tensors are supported, got {size_bits}-bit metadata.")

    size_bytes = 1
    for dim in shape:
        size_bytes *= dim

    return QuantizedTensorInfo(
        name=str(node["name"]),
        shape=shape,
        scale=float(scales[0]),
        zero_point=int(zero_points[0]),
        size_bytes=size_bytes,
    )


def select_dataset_partition(args: argparse.Namespace):
    dataset = load_preproc_dataset(args.dataset)
    x_array, y_array = dataset.as_arrays()
    partitions = split_dataset(x_array, y_array)

    if args.split == "train":
        x_selected = partitions.x_train
        y_selected = partitions.y_train
        split_description = "first 70% of the dataset"
    elif args.split == "val":
        x_selected = partitions.x_val
        y_selected = partitions.y_val
        split_description = "next 20% of the dataset"
    elif args.split == "test":
        x_selected = partitions.x_test
        y_selected = partitions.y_test
        split_description = "last 10% of the dataset"
    else:
        x_selected = x_array
        y_selected = y_array
        split_description = "entire dataset"

    if args.limit is not None:
        if args.limit <= 0:
            raise ValueError("--limit must be greater than zero.")
        x_selected = x_selected[: args.limit]
        y_selected = y_selected[: args.limit]

    return dataset, x_selected.astype(np.float32), y_selected.astype(np.float32), split_description


def quantize_input_sample(sample: np.ndarray, tensor_info: QuantizedTensorInfo) -> np.ndarray:
    if sample.ndim != 1:
        raise ValueError(f"Expected a 1D feature vector, got shape {sample.shape}.")
    if sample.shape[0] != tensor_info.size_bytes:
        raise ValueError(
            f"Sample length {sample.shape[0]} does not match model input size {tensor_info.size_bytes}."
        )
    quantized = np.rint(sample / tensor_info.scale + tensor_info.zero_point)
    clipped = np.clip(quantized, -128, 127)
    return clipped.astype(np.int8)


def dequantize_output_value(raw_output: int, tensor_info: QuantizedTensorInfo) -> float:
    return (float(raw_output) - float(tensor_info.zero_point)) * tensor_info.scale


def read_exact(port: serial.Serial, size: int, timeout_seconds: float) -> bytes:
    deadline = time.monotonic() + timeout_seconds
    buffer = bytearray()

    while len(buffer) < size:
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Timed out while reading {size} bytes from the serial port.")

        chunk = port.read(size - len(buffer))
        if chunk:
            buffer.extend(chunk)

    return bytes(buffer)


def read_until_magic(port: serial.Serial, magic: bytes, timeout_seconds: float) -> None:
    deadline = time.monotonic() + timeout_seconds
    matched = 0

    while matched < len(magic):
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Timed out while waiting for response magic {magic!r}.")

        chunk = port.read(1)
        if not chunk:
            continue

        byte = chunk[0]
        if byte == magic[matched]:
            matched += 1
        else:
            matched = 1 if byte == magic[0] else 0


def exchange_inference_request(
    port: serial.Serial,
    payload: bytes,
    timeout_seconds: float,
) -> tuple[int, float]:
    request = struct.pack("<4sH", REQUEST_MAGIC, len(payload)) + payload
    port.write(request)
    port.flush()

    read_until_magic(port, RESPONSE_MAGIC, timeout_seconds=timeout_seconds)
    response = read_exact(port, RESPONSE_PAYLOAD_SIZE, timeout_seconds=timeout_seconds)
    status = response[0]
    raw_output = struct.unpack("<b", response[1:2])[0]
    float_output = struct.unpack("<f", response[2:6])[0]
    return raw_output, float_output if status == 0 else _raise_status_error(status)


def _raise_status_error(status: int):
    if status == 1:
        raise RuntimeError("STM32 rejected the request because the payload length is wrong.")
    if status == 2:
        raise RuntimeError("STM32 reported an inference failure.")
    raise RuntimeError(f"STM32 returned an unknown status code: {status}")


def compute_within_relative_tolerance(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    tolerance_ratio: float = 0.10,
) -> float:
    y_true_flat = np.asarray(y_true, dtype=np.float32).reshape(-1)
    y_pred_flat = np.asarray(y_pred, dtype=np.float32).reshape(-1)
    allowed_error = np.abs(y_true_flat) * tolerance_ratio
    absolute_error = np.abs(y_pred_flat - y_true_flat)
    return float(np.mean(absolute_error <= allowed_error))


def plot_absolute_error_histogram(errors: np.ndarray, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(8, 5))
    axis.hist(np.asarray(errors, dtype=np.float32), bins=20, color="#3A6EA5", alpha=0.9)
    axis.set_title("Absolute Error Distribution")
    axis.set_xlabel("Absolute error")
    axis.set_ylabel("Count")
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)


def save_predictions_table(
    output_path: Path,
    y_true: np.ndarray,
    predictions: np.ndarray,
    raw_outputs: np.ndarray,
    latencies_ms: np.ndarray,
    output_tensor: QuantizedTensorInfo,
) -> None:
    y_true_flat = np.asarray(y_true, dtype=np.float32).reshape(-1)
    pred_flat = np.asarray(predictions, dtype=np.float32).reshape(-1)
    raw_flat = np.asarray(raw_outputs, dtype=np.int8).reshape(-1)
    latency_flat = np.asarray(latencies_ms, dtype=np.float32).reshape(-1)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            [
                "sample_index",
                "y_true",
                "stm32_prediction",
                "stm32_quantized_output",
                "stm32_prediction_from_raw",
                "abs_error",
                "within_0p10",
                "within_10pct_target",
                "latency_ms",
            ]
        )

        for index, (y_value, prediction, raw_output, latency_ms) in enumerate(
            zip(y_true_flat, pred_flat, raw_flat, latency_flat, strict=True)
        ):
            abs_error = abs(prediction - y_value)
            writer.writerow(
                [
                    index,
                    f"{y_value:.8f}",
                    f"{prediction:.8f}",
                    int(raw_output),
                    f"{dequantize_output_value(int(raw_output), output_tensor):.8f}",
                    f"{abs_error:.8f}",
                    int(abs_error <= 0.10),
                    int(abs_error <= abs(y_value) * 0.10),
                    f"{latency_ms:.4f}",
                ]
            )


def main() -> None:
    args = parse_args()
    if not args.dataset.exists():
        raise FileNotFoundError(f"Dataset not found: {args.dataset}")
    if not args.metadata.exists():
        raise FileNotFoundError(f"Model metadata not found: {args.metadata}")

    model_metadata = load_model_io_metadata(args.metadata)
    dataset, x_selected, y_selected, split_description = select_dataset_partition(args)

    if x_selected.shape[1] != model_metadata.input_tensor.size_bytes:
        raise ValueError(
            f"Dataset feature count {x_selected.shape[1]} does not match model input size "
            f"{model_metadata.input_tensor.size_bytes}."
        )

    predictions: list[float] = []
    raw_outputs: list[int] = []
    latencies_ms: list[float] = []

    with serial.Serial(
        port=args.port,
        baudrate=args.baudrate,
        timeout=0.1,
        write_timeout=max(args.timeout, 0.1),
    ) as port:
        if args.startup_delay > 0.0:
            time.sleep(args.startup_delay)

        port.reset_input_buffer()
        port.reset_output_buffer()

        for sample in np.asarray(x_selected, dtype=np.float32):
            quantized_payload = quantize_input_sample(sample, model_metadata.input_tensor).tobytes()
            start_time = time.perf_counter()
            raw_output, float_output = exchange_inference_request(
                port,
                payload=quantized_payload,
                timeout_seconds=args.timeout,
            )
            latency_ms = (time.perf_counter() - start_time) * 1000.0

            dequantized_from_raw = dequantize_output_value(raw_output, model_metadata.output_tensor)
            if abs(float_output - dequantized_from_raw) > 1e-5:
                raise RuntimeError(
                    "STM32 float output does not match the dequantized int8 output returned in the same frame."
                )

            raw_outputs.append(raw_output)
            predictions.append(float_output)
            latencies_ms.append(latency_ms)

    prediction_array = np.asarray(predictions, dtype=np.float32).reshape(-1, 1)
    raw_output_array = np.asarray(raw_outputs, dtype=np.int8)
    latency_array = np.asarray(latencies_ms, dtype=np.float32)
    metrics = compute_regression_metrics(y_selected, prediction_array)
    metrics["within_10pct_of_target"] = compute_within_relative_tolerance(y_selected, prediction_array)
    metrics["latency_ms_mean"] = float(np.mean(latency_array))
    metrics["latency_ms_p95"] = float(np.percentile(latency_array, 95))
    metrics["latency_ms_max"] = float(np.max(latency_array))

    results_dir = create_results_dir(args.results_root)
    metrics_path = results_dir / "stm32_uart_metrics.json"
    predictions_plot_path = results_dir / "stm32_uart_predictions.png"
    error_histogram_path = results_dir / "stm32_uart_abs_error_histogram.png"
    predictions_table_path = results_dir / "stm32_uart_predictions.csv"
    summary_path = results_dir / "summary.json"

    write_json(metrics, metrics_path)
    plot_predictions_vs_targets(y_selected, prediction_array, predictions_plot_path)
    plot_absolute_error_histogram(
        np.abs(prediction_array.reshape(-1) - y_selected.reshape(-1)),
        error_histogram_path,
    )
    save_predictions_table(
        predictions_table_path,
        y_selected,
        prediction_array,
        raw_output_array,
        latency_array,
        model_metadata.output_tensor,
    )

    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "dataset_path": str(args.dataset),
        "metadata_path": str(args.metadata),
        "results_dir": str(results_dir),
        "serial_port": args.port,
        "baudrate": args.baudrate,
        "timeout_seconds": args.timeout,
        "startup_delay_seconds": args.startup_delay,
        "split": args.split,
        "split_description": split_description,
        "samples_evaluated": int(len(prediction_array)),
        "dataset_features": int(dataset.num_features),
        "input_quantization": {
            "scale": model_metadata.input_tensor.scale,
            "zero_point": model_metadata.input_tensor.zero_point,
            "size_bytes": model_metadata.input_tensor.size_bytes,
        },
        "output_quantization": {
            "scale": model_metadata.output_tensor.scale,
            "zero_point": model_metadata.output_tensor.zero_point,
            "size_bytes": model_metadata.output_tensor.size_bytes,
        },
        "metrics": metrics,
        "predictions_plot_path": str(predictions_plot_path),
        "error_histogram_path": str(error_histogram_path),
        "predictions_table_path": str(predictions_table_path),
    }
    write_json(summary, summary_path)

    print(f"Evaluated samples: {len(prediction_array)}")
    print(f"Split: {args.split} ({split_description})")
    print(f"RMSE: {metrics['rmse']:.6f}")
    print(f"MAE: {metrics['mae']:.6f}")
    print(f"R^2: {metrics['r2']:.6f}")
    print(f"Within +/-0.10: {metrics['within_0p10'] * 100.0:.2f}%")
    print(f"Within 10% of target: {metrics['within_10pct_of_target'] * 100.0:.2f}%")
    print(f"Mean latency: {metrics['latency_ms_mean']:.3f} ms")
    print(f"Results saved to: {results_dir}")


if __name__ == "__main__":
    main()
