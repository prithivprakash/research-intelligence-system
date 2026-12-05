class IngestionError(Exception):
    """A document could not be ingested. `status_code` is the HTTP status to return."""

    status_code = 422


class UnsupportedType(IngestionError):
    status_code = 415


class TooLarge(IngestionError):
    status_code = 413


class BadUrl(IngestionError):
    status_code = 400


class FetchFailed(IngestionError):
    status_code = 502
