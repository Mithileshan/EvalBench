from contextlib import contextmanager, ExitStack
import logging
import os
from threading import Lock

_logger = logging.getLogger(__name__)
_failures = 0
_lock = Lock()


def trace_failures():
    """Count span start, update or close errors that were suppressed."""
    return _failures


def record_failure(stage, error):
    """Count an error from an optional trace operation."""
    global _failures
    with _lock:
        _failures += 1
    _logger.warning("Langfuse trace %s failed: %s", stage, type(error).__name__)


@contextmanager
def trace(run_id, case_id, adapter):
    # Local traces live in the SQLite report even if remote delivery fails.
    stack = ExitStack()
    span = None
    if os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"):
        try:
            from langfuse import get_client
            span = stack.enter_context(get_client().start_as_current_observation(
                name=adapter, as_type="span", metadata={"run_id": run_id, "case_id": case_id}))
        except Exception as exc:
            record_failure("start", exc)
    try:
        yield span
    finally:
        try:
            stack.close()
        except Exception as exc:
            record_failure("close", exc)
