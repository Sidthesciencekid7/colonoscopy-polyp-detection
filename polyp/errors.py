"""Errors the app explains to the user. No heavy imports here."""


class AnalysisError(Exception):
    """Base class for errors the app explains to the user."""


class MissingModelError(AnalysisError):
    pass


class InvalidModelError(AnalysisError):
    pass


class UnreadableVideoError(AnalysisError):
    pass


class MissingFfmpegError(AnalysisError):
    pass


class EncodingError(AnalysisError):
    pass
