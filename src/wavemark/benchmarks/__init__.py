"""Benchmarking, corrupted-copy Doctor harness, and operating-envelope evaluation."""

from wavemark.benchmarks.corruptions import (
    CORRUPTION_KINDS,
    create_corrupted_copy,
    evaluate_doctor_on_corruptions,
)
from wavemark.benchmarks.runner import run_catalogue_benchmark

__all__ = [
    "CORRUPTION_KINDS",
    "create_corrupted_copy",
    "evaluate_doctor_on_corruptions",
    "run_catalogue_benchmark",
]
