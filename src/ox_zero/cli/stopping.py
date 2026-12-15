"""Stop signals for searches, as specified in docs/design/cli.md#stopping.

The first SIGINT or SIGTERM only asks the search to stop; the search loop checks for it after
every simulation. A second one kills the process at once with the signal's default behaviour.
"""

import os
import signal
from collections.abc import Iterator
from contextlib import contextmanager

SIGNALS = (signal.SIGINT, signal.SIGTERM)


class StopRequest:
    """Whether a stop signal has arrived."""

    def __init__(self) -> None:
        self.requested = False


@contextmanager
def stop_signals() -> Iterator[StopRequest]:
    """Handle stop signals while the block runs, then restore the previous handlers."""
    stop = StopRequest()

    def handle(signum: int, frame: object) -> None:
        if not stop.requested:
            stop.requested = True
            return
        # A second signal: die of it, so the shell reports 130 or 143.
        signal.signal(signum, signal.SIG_DFL)
        os.kill(os.getpid(), signum)

    previous = {signum: signal.signal(signum, handle) for signum in SIGNALS}
    try:
        yield stop
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
