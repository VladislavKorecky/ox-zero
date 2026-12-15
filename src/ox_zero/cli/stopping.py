"""Stop signals for searches, as specified in docs/design/cli.md#stopping.

The first SIGINT or SIGTERM only asks the search to stop; the search loop checks for it after
every simulation. It also hands both signals back to the operating system's default, so a
second one kills the process at once, without waiting for Python to run a handler.
"""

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
    """Handle stop signals while the block runs.

    Afterwards the previous handlers come back, unless a stop was requested: then the process
    is on its way out and a further signal must still kill it, so the defaults stay.
    """
    stop = StopRequest()

    # TODO: Python runs this handler only between bytecodes, so a first signal during a long
    # C call (such as loading network weights) waits for the call to end. Waiting for the
    # signals with signal.sigwait in a helper thread would react at once.
    def handle(signum: int, frame: object) -> None:
        stop.requested = True
        for each in SIGNALS:
            signal.signal(each, signal.SIG_DFL)

    previous = {signum: signal.signal(signum, handle) for signum in SIGNALS}
    try:
        yield stop
    finally:
        if not stop.requested:
            for signum, handler in previous.items():
                signal.signal(signum, handler)
