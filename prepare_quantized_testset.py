from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from main import DEFAULT_DATASET_PATH, DEFAULT_OUTPUT_DIR, load_preproc_dataset, split_dataset

DEFAULT_TESTSET_NPZ_PATH = DEFAULT_OUTPUT_DIR / "quantized_test_last_10pct.npz"


def _input_dtype(value: str) -> str:
    normalized = value.lower()
    if normalized not in {"float32", "int8"}:
        raise argparse.ArgumentTypeError("Input dtype must be either 'float32' or 'int8'.")
    return normalized


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export the last 10% test split to a compressed NPZ file."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_TESTSET_NPZ_PATH)
    parser.add_argument("--input-key", default="X")
    parser.add_argument("--output-key", default="Y")
    parser.add_argument("--input-dtype", type=_input_dtype, default="float32")
    parser.add_argument(
        "--input-scale",
        type=float,
        help="Quantized model input scale. Required with --input-dtype int8.",
    )
    parser.add_argument(
        "--input-zero-point",
        type=int,
        help="Quantized model input zero-point. Required with --input-dtype int8.",
    )
    return parser.parse_args()


def _quantize_input_to_int8(
    x_test: np.ndarray,
    input_scale: float,
    input_zero_point: int,
) -> np.ndarray:
    if input_scale <= 0.0:
        raise ValueError("--input-scale must be greater than zero for int8 export.")
    if not -128 <= input_zero_point <= 127:
        raise ValueError("--input-zero-point must be in the int8 range [-128, 127].")

    quantized = np.rint(x_test / input_scale + input_zero_point)
    clipped = np.clip(quantized, -128, 127)
    return clipped.astype(np.int8)


def main() -> None:
    args = parse_args()
    if args.input_dtype == "int8":
        if args.input_scale is None or args.input_zero_point is None:
            raise ValueError(
                "int8 export requires both --input-scale and --input-zero-point."
            )

    dataset = load_preproc_dataset(args.dataset)
    x_array, y_array = dataset.as_arrays()
    partitions = split_dataset(x_array, y_array)
    x_test = partitions.x_test.astype(np.float32)
    y_test = partitions.y_test.astype(np.float32)

    if args.input_dtype == "int8":
        x_export = _quantize_input_to_int8(
            x_test=x_test,
            input_scale=args.input_scale,
            input_zero_point=args.input_zero_point,
        )
    else:
        x_export = x_test

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        **{
            args.input_key: x_export,
            args.output_key: y_test,
        },
    )

    print(f"Saved quantized-model test set to: {args.output}")
    print(f"Test samples: {len(x_test)}")
    print(f"Feature order follows worksheet column order for {x_test.shape[1]} wavelengths.")
    print(f"{args.input_key} shape: {x_export.shape}, dtype: {x_export.dtype}")
    print(f"{args.output_key} shape: {y_test.shape}, dtype: {y_test.dtype}")


if __name__ == "__main__":
    main()
