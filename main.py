from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import posixpath
from typing import Any
from xml.etree import ElementTree as ET
from zipfile import ZipFile

MAIN_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
DOC_REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PKG_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"

ROW_TAG = f"{{{MAIN_NS}}}row"
CELL_TAG = f"{{{MAIN_NS}}}c"
VALUE_TAG = f"{{{MAIN_NS}}}v"

DEFAULT_DATASET_PATH = Path(__file__).with_name("Dataset_2.xlsx")
DEFAULT_SHEET_NAME = "preproc"
DEFAULT_OUTPUT_DIR = Path(__file__).with_name("artifacts")
DEFAULT_MODEL_NAME = "nitrogen_regressor"
DEFAULT_QUANTIZED_TFLITE_NAME = f"{DEFAULT_MODEL_NAME}_quant_int8.tflite"
DEFAULT_QUANTIZED_ONNX_NAME = f"{DEFAULT_MODEL_NAME}_quant_int8.onnx"
DEFAULT_METRICS_REPORT_NAME = "test_metrics.json"
DEFAULT_EPOCHS = 100
DEFAULT_BATCH_SIZE = 32
DEFAULT_RANDOM_SEED = 42
DEFAULT_MPLCONFIGDIR = Path("/tmp/embeddedsystems-matplotlib")
DEFAULT_REPRESENTATIVE_DATASET_SAMPLES = 256
CONV_KERNEL_L2 = 1e-3
USE_EARLY_STOPPING = True
EARLY_STOPPING_MONITOR = "val_mse"
EARLY_STOPPING_MIN_DELTA = 1e-3
EARLY_STOPPING_PATIENCE = 12
EARLY_STOPPING_START_EPOCH = 10

os.environ.setdefault("MPLCONFIGDIR", str(DEFAULT_MPLCONFIGDIR))


@dataclass(slots=True)
class SpectralDataset:
    wavelengths_nm: list[float]
    features: list[list[float]]
    targets: list[float]
    target_column_name: str

    @property
    def num_samples(self) -> int:
        return len(self.targets)

    @property
    def num_features(self) -> int:
        return len(self.wavelengths_nm)

    def as_arrays(self):
        import numpy as np

        x_array = np.asarray(self.features, dtype=np.float32)
        y_array = np.asarray(self.targets, dtype=np.float32).reshape(-1, 1)
        return x_array, y_array

    def as_tensors(self):
        import tensorflow as tf

        x_array, y_array = self.as_arrays()
        x_tensor = tf.convert_to_tensor(x_array, dtype=tf.float32)
        y_tensor = tf.convert_to_tensor(y_array, dtype=tf.float32)
        return x_tensor, y_tensor


def build_feature_normalization_layer(x_train):
    import tensorflow as tf

    normalization_layer = tf.keras.layers.Normalization(
        axis=-1,
        name="feature_normalization",
    )
    normalization_layer.adapt(x_train)
    return normalization_layer


def build_regression_model(num_features: int, normalization_layer):
    import tensorflow as tf

    regularizer = tf.keras.regularizers.l2(CONV_KERNEL_L2)

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(num_features,)),
            normalization_layer,
            # Conv1D expects input shaped as (timesteps, channels).
            tf.keras.layers.Reshape((num_features, 1)),
            tf.keras.layers.Conv1D(
                filters=32,
                kernel_size=5,
                padding="same",
                activation="relu",
                kernel_regularizer=regularizer,
            ),
            tf.keras.layers.Conv1D(
                filters=64,
                kernel_size=5,
                padding="same",
                activation="relu",
                kernel_regularizer=regularizer,
            ),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(1, activation="linear"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="mse",
        metrics=[tf.keras.metrics.MeanSquaredError(name="mse")],
    )
    return model


def build_training_callbacks():
    import tensorflow as tf

    callbacks = []
    if USE_EARLY_STOPPING:
        callbacks.append(
            tf.keras.callbacks.EarlyStopping(
                monitor=EARLY_STOPPING_MONITOR,
                min_delta=EARLY_STOPPING_MIN_DELTA,
                patience=EARLY_STOPPING_PATIENCE,
                mode="min",
                restore_best_weights=True,
                start_from_epoch=EARLY_STOPPING_START_EPOCH,
            )
        )
    return callbacks


@dataclass(slots=True)
class DatasetPartitions:
    x_train: Any
    y_train: Any
    x_val: Any
    y_val: Any
    x_test: Any
    y_test: Any


def split_dataset(x_array, y_array) -> DatasetPartitions:
    num_samples = len(x_array)
    if num_samples != len(y_array):
        raise ValueError("Features and targets must contain the same number of samples.")

    train_end = int(num_samples * 0.7)
    val_end = int(num_samples * 0.9)

    if train_end == 0 or train_end == val_end or val_end == num_samples:
        raise ValueError(
            "Dataset is too small to create non-empty train/validation/test splits."
        )

    return DatasetPartitions(
        x_train=x_array[:train_end],
        y_train=y_array[:train_end],
        x_val=x_array[train_end:val_end],
        y_val=y_array[train_end:val_end],
        x_test=x_array[val_end:],
        y_test=y_array[val_end:],
    )


def export_model_to_onnx(model, num_features: int, output_path: Path) -> None:
    import tensorflow as tf
    import tf2onnx

    input_signature = (
        tf.TensorSpec((None, num_features), tf.float32, name="reflectance"),
    )

    @tf.function(input_signature=input_signature)
    def inference_fn(reflectance):
        return model(reflectance, training=False)

    model_proto, _ = tf2onnx.convert.from_function(
        inference_fn,
        input_signature=input_signature,
        opset=13,
    )
    output_path.write_bytes(model_proto.SerializeToString())


def export_model_to_quantized_tflite(model, representative_inputs, output_path: Path) -> None:
    import numpy as np
    import tensorflow as tf

    representative_array = np.asarray(
        representative_inputs[:DEFAULT_REPRESENTATIVE_DATASET_SAMPLES],
        dtype=np.float32,
    )
    if len(representative_array) == 0:
        raise ValueError("Representative dataset cannot be empty for int8 quantization.")

    def representative_dataset():
        for sample in representative_array:
            yield [sample.reshape(1, -1)]

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    output_path.write_bytes(converter.convert())


def export_quantized_tflite_to_onnx(tflite_path: Path, output_path: Path) -> None:
    import tf2onnx

    model_proto, _ = tf2onnx.convert.from_tflite(
        str(tflite_path),
        opset=13,
    )
    output_path.write_bytes(model_proto.SerializeToString())


def plot_training_history(history, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    matplotlib_cache_dir = output_path.parent / ".matplotlib"
    matplotlib_cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_cache_dir))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = range(1, len(history["loss"]) + 1)
    figure, axis = plt.subplots(figsize=(9, 5))
    axis.plot(epochs, history["loss"], label="Train loss", linewidth=2)
    axis.plot(epochs, history["val_loss"], label="Validation loss", linewidth=2)
    axis.set_title("Training And Validation Loss")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("MSE loss")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)


def plot_predictions_vs_targets(y_true, y_pred, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    matplotlib_cache_dir = output_path.parent / ".matplotlib"
    matplotlib_cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_cache_dir))

    import matplotlib
    import numpy as np

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    y_true_flat = np.asarray(y_true, dtype=np.float32).reshape(-1)
    y_pred_flat = np.asarray(y_pred, dtype=np.float32).reshape(-1)
    sample_index = np.arange(len(y_true_flat))
    diagonal_min = float(min(y_true_flat.min(), y_pred_flat.min()))
    diagonal_max = float(max(y_true_flat.max(), y_pred_flat.max()))

    figure, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(sample_index, y_true_flat, label="Real", linewidth=1.8)
    axes[0].plot(sample_index, y_pred_flat, label="Predicted", linewidth=1.8)
    axes[0].set_title("Test Targets Vs Predictions")
    axes[0].set_xlabel("Test sample")
    axes[0].set_ylabel("Nitrogen content")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].scatter(y_true_flat, y_pred_flat, s=18, alpha=0.7)
    axes[1].plot(
        [diagonal_min, diagonal_max],
        [diagonal_min, diagonal_max],
        linestyle="--",
        linewidth=1.5,
        color="black",
    )
    axes[1].set_title("Predicted Vs Real")
    axes[1].set_xlabel("Real nitrogen content")
    axes[1].set_ylabel("Predicted nitrogen content")
    axes[1].grid(alpha=0.25)

    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)


def save_model_artifacts(
    model,
    num_features: int,
    output_dir: Path,
    representative_inputs,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)

    keras_path = output_dir / f"{DEFAULT_MODEL_NAME}.keras"
    h5_path = output_dir / f"{DEFAULT_MODEL_NAME}.h5"
    onnx_path = output_dir / f"{DEFAULT_MODEL_NAME}.onnx"
    quantized_tflite_path = output_dir / DEFAULT_QUANTIZED_TFLITE_NAME
    quantized_onnx_path = output_dir / DEFAULT_QUANTIZED_ONNX_NAME

    model.save(keras_path)
    model.save(h5_path)
    export_model_to_onnx(model, num_features=num_features, output_path=onnx_path)
    export_model_to_quantized_tflite(
        model,
        representative_inputs=representative_inputs,
        output_path=quantized_tflite_path,
    )
    export_quantized_tflite_to_onnx(
        tflite_path=quantized_tflite_path,
        output_path=quantized_onnx_path,
    )

    return {
        "keras": keras_path,
        "h5": h5_path,
        "onnx": onnx_path,
        "tflite_int8": quantized_tflite_path,
        "onnx_int8": quantized_onnx_path,
    }


def compute_regression_metrics(y_true, y_pred) -> dict[str, float]:
    import numpy as np

    y_true_flat = np.asarray(y_true, dtype=np.float32).reshape(-1)
    y_pred_flat = np.asarray(y_pred, dtype=np.float32).reshape(-1)
    errors = y_pred_flat - y_true_flat
    squared_errors = np.square(errors)
    absolute_errors = np.abs(errors)

    mse = float(np.mean(squared_errors))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(absolute_errors))
    mean_error = float(np.mean(errors))
    max_abs_error = float(np.max(absolute_errors))

    total_variance = float(np.sum(np.square(y_true_flat - np.mean(y_true_flat))))
    residual_variance = float(np.sum(squared_errors))
    if total_variance == 0.0:
        r2 = 1.0 if residual_variance == 0.0 else 0.0
    else:
        r2 = float(1.0 - residual_variance / total_variance)

    non_zero_mask = y_true_flat != 0.0
    if np.any(non_zero_mask):
        mape = float(
            np.mean(
                absolute_errors[non_zero_mask] / np.abs(y_true_flat[non_zero_mask])
            )
            * 100.0
        )
    else:
        mape = float("nan")

    metrics = {
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "mape_percent": mape,
        "mean_error": mean_error,
        "max_abs_error": max_abs_error,
        "within_0p05": float(np.mean(absolute_errors <= 0.05)),
        "within_0p10": float(np.mean(absolute_errors <= 0.10)),
        "within_0p25": float(np.mean(absolute_errors <= 0.25)),
        "within_0p50": float(np.mean(absolute_errors <= 0.50)),
    }
    return metrics


def save_metrics_report(metrics: dict[str, float | int], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the nitrogen regression model.")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def _cell_column(cell_reference: str) -> str:
    column = []
    for char in cell_reference:
        if char.isalpha():
            column.append(char)
            continue
        break
    return "".join(column)


def _column_number(column_name: str) -> int:
    number = 0
    for char in column_name:
        number = number * 26 + (ord(char) - ord("A") + 1)
    return number


def _sorted_cells_by_column(cells: list[ET.Element]) -> list[ET.Element]:
    def sort_key(cell: ET.Element) -> int:
        cell_reference = cell.attrib.get("r", "")
        return _column_number(_cell_column(cell_reference))

    return sorted(cells, key=sort_key)


def _numeric_value(cell: ET.Element) -> float | None:
    value_node = cell.find(VALUE_TAG)
    if value_node is None or value_node.text is None:
        return None

    try:
        return float(value_node.text)
    except ValueError:
        return None


def _resolve_sheet_path(workbook: ZipFile, sheet_name: str) -> str:
    workbook_root = ET.fromstring(workbook.read("xl/workbook.xml"))
    relationships_root = ET.fromstring(workbook.read("xl/_rels/workbook.xml.rels"))
    relationship_map = {
        relationship.attrib["Id"]: relationship.attrib["Target"]
        for relationship in relationships_root.findall(f"{{{PKG_REL_NS}}}Relationship")
    }

    sheets = workbook_root.find(f"{{{MAIN_NS}}}sheets")
    if sheets is None:
        raise ValueError("The workbook does not contain any worksheets.")

    for sheet in sheets:
        if sheet.attrib.get("name") != sheet_name:
            continue

        rel_id = sheet.attrib.get(f"{{{DOC_REL_NS}}}id")
        if rel_id is None or rel_id not in relationship_map:
            break

        target = relationship_map[rel_id]
        if target.startswith("/"):
            return target.lstrip("/")
        return posixpath.normpath(posixpath.join("xl", target))

    raise ValueError(f"Worksheet {sheet_name!r} was not found in {workbook.filename!r}.")


def load_preproc_dataset(
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    sheet_name: str = DEFAULT_SHEET_NAME,
) -> SpectralDataset:
    dataset_path = Path(dataset_path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    with ZipFile(dataset_path) as workbook:
        sheet_path = _resolve_sheet_path(workbook, sheet_name)

        with workbook.open(sheet_path) as worksheet:
            wavelengths_nm: list[float] = []
            feature_index_by_column: dict[str, int] = {}
            first_feature_column_number: int | None = None
            features: list[list[float]] = []
            targets: list[float] = []
            target_column_name: str | None = None

            for _, row in ET.iterparse(worksheet, events=("end",)):
                if row.tag != ROW_TAG:
                    continue

                row_number = int(row.attrib["r"])
                cells = _sorted_cells_by_column(row.findall(CELL_TAG))

                if row_number == 1:
                    for cell in cells:
                        cell_reference = cell.attrib.get("r")
                        if cell_reference is None:
                            continue

                        value = _numeric_value(cell)
                        if value is None:
                            continue

                        column_name = _cell_column(cell_reference)
                        feature_index_by_column[column_name] = len(wavelengths_nm)
                        wavelengths_nm.append(value)

                    if not wavelengths_nm:
                        raise ValueError(
                            f"No wavelength headers were found in worksheet {sheet_name!r}."
                        )

                    first_feature_column_number = min(
                        _column_number(column_name)
                        for column_name in feature_index_by_column
                    )
                    row.clear()
                    continue

                if first_feature_column_number is None:
                    raise ValueError("The wavelength header row must be read before data rows.")

                x_row: list[float | None] = [None] * len(wavelengths_nm)
                y_value: float | None = None

                for cell in cells:
                    cell_reference = cell.attrib.get("r")
                    if cell_reference is None:
                        continue

                    value = _numeric_value(cell)
                    if value is None:
                        continue

                    column_name = _cell_column(cell_reference)
                    feature_index = feature_index_by_column.get(column_name)

                    if feature_index is not None:
                        x_row[feature_index] = value
                        continue

                    if _column_number(column_name) >= first_feature_column_number:
                        continue

                    if target_column_name is None:
                        target_column_name = column_name

                    if column_name != target_column_name:
                        raise ValueError(
                            "Unexpected non-empty column before the spectral features: "
                            f"row {row_number}, column {column_name}. "
                            f"Expected only target column {target_column_name}."
                        )

                    if y_value is not None:
                        raise ValueError(
                            f"Row {row_number} contains multiple values in target column "
                            f"{target_column_name}."
                        )

                    y_value = value

                row.clear()

                if y_value is None:
                    if any(value is not None for value in x_row):
                        raise ValueError(f"Row {row_number} does not contain a target value.")
                    continue

                missing_feature_index = next(
                    (index for index, value in enumerate(x_row) if value is None),
                    None,
                )
                if missing_feature_index is not None:
                    raise ValueError(
                        "Missing reflectance value at row "
                        f"{row_number} for wavelength {wavelengths_nm[missing_feature_index]:.1f} nm."
                    )

                features.append([value for value in x_row if value is not None])
                targets.append(y_value)

    return SpectralDataset(
        wavelengths_nm=wavelengths_nm,
        features=features,
        targets=targets,
        target_column_name=target_column_name or "",
    )


def main() -> None:
    import numpy as np
    import tensorflow as tf

    args = parse_args()
    tf.keras.utils.set_random_seed(DEFAULT_RANDOM_SEED)

    dataset = load_preproc_dataset()
    x_array, y_array = dataset.as_arrays()
    partitions = split_dataset(x_array, y_array)
    normalization_layer = build_feature_normalization_layer(partitions.x_train)
    model = build_regression_model(dataset.num_features, normalization_layer)
    training_callbacks = build_training_callbacks()

    print(f"Loaded worksheet {DEFAULT_SHEET_NAME!r} from {DEFAULT_DATASET_PATH.name}")
    print(f"Samples: {dataset.num_samples}")
    print(f"Features per sample: {dataset.num_features}")
    print(
        "Wavelength range (nm): "
        f"{dataset.wavelengths_nm[0]:.1f} -> {dataset.wavelengths_nm[-1]:.1f}"
    )
    print(f"Target column: {dataset.target_column_name}")
    print(f"X shape: {x_array.shape}")
    print(f"y shape: {y_array.shape}")
    print(
        "Split sizes: "
        f"train={len(partitions.x_train)}, "
        f"val={len(partitions.x_val)}, "
        f"test={len(partitions.x_test)}"
    )
    print(
        "Input preprocessing: "
        "feature-wise normalization adapted on the training split only"
    )
    print(f"Conv kernel L2 regularization: {CONV_KERNEL_L2}")
    if USE_EARLY_STOPPING:
        print(
            "Early stopping: "
            f"enabled, "
            f"monitor={EARLY_STOPPING_MONITOR}, "
            f"min_delta={EARLY_STOPPING_MIN_DELTA}, "
            f"patience={EARLY_STOPPING_PATIENCE}, "
            f"start_from_epoch={EARLY_STOPPING_START_EPOCH}"
        )
    else:
        print("Early stopping: disabled")

    print("First 2 parsed rows:")
    for index in range(min(2, dataset.num_samples)):
        print(f"Row {index + 1}: y={dataset.targets[index]}")
        print(
            "  X first 5 values: "
            f"{dataset.features[index][:5]} "
            f"at wavelengths {dataset.wavelengths_nm[:5]}"
        )
        print(
            "  X last 5 values: "
            f"{dataset.features[index][-5:]} "
            f"at wavelengths {dataset.wavelengths_nm[-5:]}"
        )

    model.summary()

    history = model.fit(
        partitions.x_train,
        partitions.y_train,
        validation_data=(partitions.x_val, partitions.y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        shuffle=True,
        verbose=2,
        callbacks=training_callbacks,
    )
    test_objective, test_mse = model.evaluate(
        partitions.x_test,
        partitions.y_test,
        verbose=0,
    )
    test_objective = float(test_objective)
    test_mse = float(test_mse)
    test_predictions = model.predict(partitions.x_test, verbose=0)
    regression_metrics = compute_regression_metrics(partitions.y_test, test_predictions)

    artifact_paths = save_model_artifacts(
        model,
        num_features=dataset.num_features,
        output_dir=args.output_dir,
        representative_inputs=partitions.x_train,
    )
    loss_plot_path = args.output_dir / "loss_history.png"
    predictions_plot_path = args.output_dir / "test_predictions.png"
    metrics_report_path = args.output_dir / DEFAULT_METRICS_REPORT_NAME
    plot_training_history(history.history, loss_plot_path)
    plot_predictions_vs_targets(
        partitions.y_test,
        test_predictions,
        predictions_plot_path,
    )
    metrics_report = {
        "epochs_completed": len(history.history["loss"]),
        "best_validation_mse": float(min(history.history["val_mse"])),
        "test_objective_mse_plus_l2": test_objective,
        "test_metric_mse": test_mse,
        **regression_metrics,
    }
    save_metrics_report(metrics_report, metrics_report_path)

    print(f"Test objective (MSE + L2): {test_objective:.6f}")
    print(f"Test metric MSE: {test_mse:.6f}")
    print(f"Prediction RMSE on test split: {regression_metrics['rmse']:.6f}")
    print(f"Prediction MAE on test split: {regression_metrics['mae']:.6f}")
    print(f"Prediction R^2 on test split: {regression_metrics['r2']:.6f}")
    print(f"Within +/-0.10: {regression_metrics['within_0p10'] * 100.0:.2f}%")
    print(f"Within +/-0.25: {regression_metrics['within_0p25'] * 100.0:.2f}%")
    print(f"Epochs completed: {len(history.history['loss'])}")
    print(f"Best validation MSE: {min(history.history['val_mse']):.6f}")
    print("Saved model artifacts:")
    for suffix, path in artifact_paths.items():
        print(f"  {suffix}: {path}")
    print(f"Saved plot: {loss_plot_path}")
    print(f"Saved plot: {predictions_plot_path}")
    print(f"Saved metrics report: {metrics_report_path}")


if __name__ == "__main__":
    main()
