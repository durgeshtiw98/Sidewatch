"""Explicit execution-backend selection; native failures never fall back silently."""

from .pipeline import Pipeline
from contextlib import contextmanager


def make_pipeline(config=None, algorithm="footprint", backend="python"):
    if backend == "python":
        return Pipeline(config, algorithm)
    if backend == "cpp":
        from .native import NativePipeline
        return NativePipeline(config, algorithm)
    raise ValueError(f"Unknown execution backend: {backend!r}")


@contextmanager
def pipeline_context(config=None, algorithm="footprint", backend="python"):
    pipeline = make_pipeline(config, algorithm, backend)
    try:
        yield pipeline
    finally:
        close = getattr(pipeline, "close", None)
        if close is not None:
            close()
