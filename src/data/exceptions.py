class DataIngestionError(Exception):
    """Raised when an uploaded source file cannot be read safely."""


class ColumnMappingError(Exception):
    """Raised when the selected source-to-standard column mapping is invalid."""


class DataValidationError(Exception):
    """Raised when critical data-quality issues prevent ETL processing."""


class StorageError(Exception):
    """Raised when a storage backend cannot complete an operation."""
