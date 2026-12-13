from enum import Enum


class Status(str, Enum):
    OK = "ok"
    NO_FACE = "no_face"
    UNSUPPORTED = "unsupported"
    CORRUPT = "corrupt"
    TOO_LONG = "too_long"
    TOO_LARGE = "too_large"
    TOO_SMALL = "too_small"


class MediaError(Exception):
    def __init__(self, status: Status, message: str):
        super().__init__(message)
        self.status, self.message = status, message