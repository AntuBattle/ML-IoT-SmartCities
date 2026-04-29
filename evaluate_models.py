from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path

from main import (
    DEFAULT_DATASET_PATH,
    DEFAULT_MODEL_NAME,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_QUANTIZED_TFLITE_NAME,
    compute_regression_metrics,
    load_preproc_dataset,
    plot_predictions_vs_targets,
    split_dataset,
)

DEFAULT_RESULTS_ROOT = Path(__file__).with_name("results")
DEFAULT_FLOAT_MODEL_PATH = DEFAULT_OUTPUT_DIR / f"{DEFAULT_MODEL_NAME}.keras"
DEFAULT_QUANTIZED_MODEL_PATH = DEFAULT_OUTPUT_DIR / DEFAULT_QUANTIZED_TFLITE_NAME


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate the float Keras model and the quantized int8 TFLite model "
            "on the last 10%% of the dataset."
        )
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--float-model", type=Path, default=DEFAULT_FLOAT_MODEL_PATH)
    parser.add_argument(
        "--quantized-model",
        type=Path,
        default=DEFAULT_QUANTIZED_MODEL_PATH,
    )
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    return parser.parse_args()


def create_results_dir(results_root: Path) -> Path:
    timestamp = datetime.now()
    results_dir = results_root / timestamp.strftime("%d-%m") / timestamp.strftime("%H-%M")
    results_dir.mkdir(parents=True, exist_ok=True)
    return results_dir


def write_json(data: dict, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def compute_within_relative_tolerance(y_true, y_pred, tolerance_ratio: float = 0.10) -> float:
    import numpy as np

    y_true_flat = np.asarray(y_true, dtype=np.float32).reshape(-1)
    y_pred_flat = np.asarray(y_pred, dtype=np.float32).reshape(-1)
    allowed_error = np.abs(y_true_flat) * tolerance_ratio
    absolute_error = np.abs(y_pred_flat - y_true_flat)
    return float(np.mean(absolute_error <= allowed_error))


def predict_with_keras_model(model_path: Path, x_test):
    import tensorflow as tf

    model = tf.keras.models.load_model(model_path, compile=False)
    return model.predict(x_test, verbose=0)


def _quantize_input_batch(batch, input_detail):
    import numpy as np

    dtype = np.dtype(input_detail["dtype"])
    if not np.issubdtype(dtype, np.integer):
        return batch.astype(dtype)

    scale, zero_point = input_detail["quantization"]
    if scale <= 0.0:
        raise ValueError("Quantized TFLite input is missing a valid scale.")

    info = np.iinfo(dtype)
    quantized = np.rint(batch / scale + zero_point)
    return np.clip(quantized, info.min, info.max).astype(dtype)


def _dequantize_output_batch(batch, output_detail):
    import numpy as np

    dtype = np.dtype(output_detail["dtype"])
    if not np.issubdtype(dtype, np.integer):
        return batch.astype(np.float32)

    scale, zero_point = output_detail["quantization"]
    if scale <= 0.0:
        raise ValueError("Quantized TFLite output is missing a valid scale.")

    return (batch.astype(np.float32) - zero_point) * scale


def predict_with_tflite_model(model_path: Path, x_test):
    import numpy as np
    import tensorflow as tf

    interpreter = tf.lite.Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    if len(input_details) != 1 or len(output_details) != 1:
        raise ValueError("This evaluator supports only single-input single-output TFLite models.")

    input_detail = input_details[0]
    output_detail = output_details[0]

    interpreter.resize_tensor_input(
        input_detail["index"],
        [1, x_test.shape[1]],
        strict=False,
    )
    interpreter.allocate_tensors()
    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]

    predictions: list[np.ndarray] = []
    for sample in np.asarray(x_test, dtype=np.float32):
        input_batch = sample.reshape(1, -1)
        quantized_input = _quantize_input_batch(input_batch, input_detail)
        interpreter.set_tensor(input_detail["index"], quantized_input)
        interpreter.invoke()
        raw_output = interpreter.get_tensor(output_detail["index"])
        predictions.append(_dequantize_output_batch(raw_output, output_detail))

    return np.concatenate(predictions, axis=0)


def build_metrics(y_true, y_pred) -> dict[str, float]:
    metrics = compute_regression_metrics(y_true, y_pred)
    metrics["within_10pct_of_target"] = compute_within_relative_tolerance(y_true, y_pred)
    return metrics


def save_predictions_table(
    output_path: Path,
    y_true,
    float_predictions,
    quantized_predictions,
) -> None:
    import numpy as np

    y_true_flat = np.asarray(y_true, dtype=np.float32).reshape(-1)
    float_pred_flat = np.asarray(float_predictions, dtype=np.float32).reshape(-1)
    quant_pred_flat = np.asarray(quantized_predictions, dtype=np.float32).reshape(-1)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            [
                "sample_index",
                "y_true",
                "float_prediction",
                "quantized_prediction",
                "float_abs_error",
                "quantized_abs_error",
                "float_within_0p10",
                "quantized_within_0p10",
                "float_within_10pct_target",
                "quantized_within_10pct_target",
            ]
        )

        for index, (y_value, float_pred, quant_pred) in enumerate(
            zip(y_true_flat, float_pred_flat, quant_pred_flat, strict=True)
        ):
            float_abs_error = abs(float_pred - y_value)
            quant_abs_error = abs(quant_pred - y_value)
            max_relative_error = abs(y_value) * 0.10
            writer.writerow(
                [
                    index,
                    f"{y_value:.8f}",
                    f"{float_pred:.8f}",
                    f"{quant_pred:.8f}",
                    f"{float_abs_error:.8f}",
                    f"{quant_abs_error:.8f}",
                    int(float_abs_error <= 0.10),
                    int(quant_abs_error <= 0.10),
                    int(float_abs_error <= max_relative_error),
                    int(quant_abs_error <= max_relative_error),
                ]
            )


def main() -> None:
    args = parse_args()
    if not args.dataset.exists():
        raise FileNotFoundError(f"Dataset not found: {args.dataset}")
    if not args.float_model.exists():
        raise FileNotFoundError(f"Float model not found: {args.float_model}")
    if not args.quantized_model.exists():
        raise FileNotFoundError(f"Quantized model not found: {args.quantized_model}")

    dataset = load_preproc_dataset(args.dataset)
    x_array, y_array = dataset.as_arrays()
    partitions = split_dataset(x_array, y_array)
    x_test = partitions.x_test
    y_test = partitions.y_test

    float_predictions = predict_with_keras_model(args.float_model, x_test)
    quantized_predictions = predict_with_tflite_model(args.quantized_model, x_test)

    float_metrics = build_metrics(y_test, float_predictions)
    quantized_metrics = build_metrics(y_test, quantized_predictions)

    results_dir = create_results_dir(args.results_root)
    float_metrics_path = results_dir / "float_model_metrics.json"
    quantized_metrics_path = results_dir / "quantized_model_metrics.json"
    predictions_table_path = results_dir / "predictions.csv"
    float_predictions_plot_path = results_dir / "float_test_predictions.png"
    quantized_predictions_plot_path = results_dir / "quantized_test_predictions.png"
    summary_path = results_dir / "summary.json"

    write_json(float_metrics, float_metrics_path)
    write_json(quantized_metrics, quantized_metrics_path)
    plot_predictions_vs_targets(y_test, float_predictions, float_predictions_plot_path)
    plot_predictions_vs_targets(
        y_test,
        quantized_predictions,
        quantized_predictions_plot_path,
    )
    save_predictions_table(
        predictions_table_path,
        y_test,
        float_predictions,
        quantized_predictions,
    )

    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "results_dir": str(results_dir),
        "dataset_path": str(args.dataset),
        "float_model_path": str(args.float_model),
        "quantized_model_path": str(args.quantized_model),
        "samples_evaluated": int(len(x_test)),
        "test_split_description": "last 10% of the dataset",
        "float_model_metrics": float_metrics,
        "quantized_model_metrics": quantized_metrics,
        "float_predictions_plot_path": str(float_predictions_plot_path),
        "quantized_predictions_plot_path": str(quantized_predictions_plot_path),
        "comparison": {
            "mse_delta_quantized_minus_float": (
                quantized_metrics["mse"] - float_metrics["mse"]
            ),
            "within_0p10_delta_quantized_minus_float": (
                quantized_metrics["within_0p10"] - float_metrics["within_0p10"]
            ),
            "within_10pct_of_target_delta_quantized_minus_float": (
                quantized_metrics["within_10pct_of_target"]
                - float_metrics["within_10pct_of_target"]
            ),
        },
    }
    write_json(summary, summary_path)

    print(f"Results directory: {results_dir}")
    print(f"Samples evaluated: {len(x_test)}")
    print("Float model (.keras):")
    print(f"  MSE: {float_metrics['mse']:.6f}")
    print(f"  RMSE: {float_metrics['rmse']:.6f}")
    print(f"  Within +/-0.10: {float_metrics['within_0p10'] * 100.0:.2f}%")
    print(
        "  Within 10% of target: "
        f"{float_metrics['within_10pct_of_target'] * 100.0:.2f}%"
    )
    print("Quantized model (.tflite int8):")
    print(f"  MSE: {quantized_metrics['mse']:.6f}")
    print(f"  RMSE: {quantized_metrics['rmse']:.6f}")
    print(f"  Within +/-0.10: {quantized_metrics['within_0p10'] * 100.0:.2f}%")
    print(
        "  Within 10% of target: "
        f"{quantized_metrics['within_10pct_of_target'] * 100.0:.2f}%"
    )
    print(f"Saved summary: {summary_path}")
    print(f"Saved predictions: {predictions_table_path}")
    print(f"Saved plot: {float_predictions_plot_path}")
    print(f"Saved plot: {quantized_predictions_plot_path}")


if __name__ == "__main__":
    main()
