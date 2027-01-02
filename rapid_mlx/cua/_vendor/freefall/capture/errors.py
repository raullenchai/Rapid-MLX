"""The one error type the capture layer raises.

The CLI, the app's control channel and the session all report a refused
capture to a person, so a refusal has to be a sentence with a cause in it
rather than a driver traceback or an import error.
"""


class CaptureError(RuntimeError):
    pass
