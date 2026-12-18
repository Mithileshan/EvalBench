from contextlib import contextmanager, ExitStack
import os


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
        except Exception:
            pass
    try:
        yield span
    finally:
        try:
            stack.close()
        except Exception:
            pass
