"""
exceptions.py
=============
User-defined exception classes for the function-fitting application.

This module provides a hierarchy of custom exceptions used throughout the
project. All project-specific exceptions inherit from a common base class
``DataProcessingError``, which itself inherits from Python's built-in
``Exception``. This design enables callers to catch either specific or
broad categories of errors as needed.

Why custom exceptions?
- They let you distinguish between different kinds of errors in your code.
- Each exception can carry extra context (file paths, table names, coordinates).
- A single ``except DataProcessingError`` catches ALL project errors at once,
  while ``except FileLoadError`` catches only file-related errors.

Exception hierarchy
-------------------
Exception                              (Python built-in)
 └── DataProcessingError               (base for all project errors)
      ├── FileLoadError                (CSV / file I/O problems)
      ├── DatabaseError                (SQLite / SQLAlchemy problems)
      ├── DataValidationError          (unexpected data shapes or values)
      └── FunctionMappingError         (test-point mapping failures)
"""


# ==========================================================================
# Base exception – common ancestor for every project-specific error
# ==========================================================================

class DataProcessingError(Exception):
    """Base exception for all data-processing errors in this application.

    Every project-specific exception inherits from this class so that a
    single ``except DataProcessingError`` clause can catch any project
    error while still allowing fine-grained handling when necessary.

    Parameters
    ----------
    message : str
        Human-readable description of what went wrong.
    details : str, optional
        Additional technical details (e.g. file paths, column names).
    """

    def __init__(self, message: str, details: str = "") -> None:
        # Store the error message and optional details as instance attributes
        # so they can be accessed later by whoever catches this exception.
        self.message = message
        self.details = details
        # Call the parent class (Exception) constructor.
        # This is required so Python's exception machinery works correctly.
        super().__init__(self.message)

    def __str__(self) -> str:
        """Return a nicely formatted error string.

        If details were provided, they are appended after a pipe character.
        Example output: "File not found | Details: File: /tmp/data.csv"
        """
        if self.details:
            return f"{self.message} | Details: {self.details}"
        return self.message


# ==========================================================================
# Specialised exceptions – each one targets a specific failure category
# ==========================================================================

class FileLoadError(DataProcessingError):
    """Raised when a CSV file cannot be found, opened, or parsed.

    Parameters
    ----------
    message : str
        Description of the file-loading problem.
    filepath : str, optional
        Path to the problematic file.
    """

    def __init__(self, message: str, filepath: str = "") -> None:
        # Pass the filepath into the details field of the parent class
        # so it appears automatically in the error message.
        super().__init__(message, details=f"File: {filepath}")
        # Also store the filepath as its own attribute so calling code
        # can access it directly via:  err.filepath
        self.filepath = filepath


class DatabaseError(DataProcessingError):
    """Raised when a database operation (create, insert, query) fails.

    Parameters
    ----------
    message : str
        Description of the database problem.
    table_name : str, optional
        Name of the affected database table.
    """

    def __init__(self, message: str, table_name: str = "") -> None:
        super().__init__(message, details=f"Table: {table_name}")
        self.table_name = table_name


class DataValidationError(DataProcessingError):
    """Raised when loaded data does not meet expected structural requirements.

    Examples include missing columns, unexpected data types, or NaN values
    in columns that should contain numeric data.

    Parameters
    ----------
    message : str
        Description of the validation failure.
    column : str, optional
        Name of the offending column (if applicable).
    """

    def __init__(self, message: str, column: str = "") -> None:
        super().__init__(message, details=f"Column: {column}")
        self.column = column


class FunctionMappingError(DataProcessingError):
    """Raised when a test data point cannot be mapped to any ideal function.

    This is an *expected* situation for points whose deviation exceeds the
    threshold (max_train_dev * sqrt(2)), so it is typically caught and
    logged rather than propagated.

    Parameters
    ----------
    message : str
        Description of the mapping failure.
    x_value : float, optional
        The x-coordinate of the unmappable test point.
    y_value : float, optional
        The y-coordinate of the unmappable test point.
    """

    def __init__(
        self, message: str, x_value: float = None, y_value: float = None
    ) -> None:
        # Only build a details string if coordinates were actually provided
        details = f"x={x_value}, y={y_value}" if x_value is not None else ""
        super().__init__(message, details=details)
        # Store coordinates as attributes so calling code can inspect them
        self.x_value = x_value
        self.y_value = y_value
