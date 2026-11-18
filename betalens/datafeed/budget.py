"""An optional task-scoped HTTP budget shared with mining worker processes."""
from contextlib import contextmanager
from contextvars import ContextVar


_QUERY_GATE = ContextVar("betalens_ch_query_gate", default=None)


def current_query_gate():
    return _QUERY_GATE.get()


def install_query_gate(gate):
    """Install a parent's semaphore for the lifetime of a dedicated worker."""
    _QUERY_GATE.set(gate)


@contextmanager
def query_budget(gate):
    token = _QUERY_GATE.set(gate)
    try:
        yield
    finally:
        _QUERY_GATE.reset(token)
