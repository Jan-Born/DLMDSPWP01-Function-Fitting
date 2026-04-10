"""
data_handler.py
===============
Data loading, analysis, and persistence logic.

This module provides the ``DataHandler`` class, which encapsulates the
full data-processing pipeline:

1. Load CSV files into pandas DataFrames.
2. Persist DataFrames to a SQLite database via SQLAlchemy ORM objects.
3. Select the four best-fitting ideal functions (least-square criterion).
4. Map test data points to the chosen ideal functions.
5. Persist mapping results to the database.

This is the core module of the application – it contains all the
business logic.  The ``main.py`` script creates a DataHandler instance
and calls its ``run()`` method to execute the entire pipeline.

All public methods include comprehensive docstrings and make use of both
standard and user-defined exception handling.
"""

from __future__ import annotations

import math
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

# Import custom exception classes from exceptions.py
from exceptions import (
    DataProcessingError,
    DataValidationError,
    DatabaseError,
    FileLoadError,
    FunctionMappingError,
)

# Import ORM model classes and the database creation helper from models.py
from models import (
    Base,
    IdealFunction,
    TestResult,
    TrainingData,
    create_database,
)


class DataHandler:
    """Central class that orchestrates data loading, analysis, and storage.

    This class is the heart of the application.  It is instantiated in
    main.py and then walks through the entire pipeline step by step.

    Parameters
    ----------
    train_path : str
        Path to the training-data CSV file.
    ideal_path : str
        Path to the ideal-functions CSV file.
    test_path : str
        Path to the test-data CSV file.
    db_path : str, optional
        SQLAlchemy connection string for the SQLite database.
        Defaults to ``"sqlite:///assignment.db"``.

    Attributes
    ----------
    train_df : pd.DataFrame
        Training data (columns: x, y1, y2, y3, y4).
    ideal_df : pd.DataFrame
        Ideal-function data (columns: x, y1 … y50).
    test_df : pd.DataFrame
        Test data (columns: x, y).
    chosen_ideals : dict
        Mapping ``{training_col: ideal_col}`` after fitting.
    max_deviations : dict
        Mapping ``{ideal_col: max_absolute_deviation}`` for each chosen
        ideal function relative to its training counterpart.
    test_results : list[dict]
        Successfully mapped test points.
    """

    def __init__(
        self,
        train_path: str,
        ideal_path: str,
        test_path: str,
        db_path: str = "sqlite:///assignment.db",
    ) -> None:
        # Store file paths for later use
        self.train_path = train_path
        self.ideal_path = ideal_path
        self.test_path = test_path
        self.db_path = db_path

        # Placeholders – these are populated during processing
        self.train_df: Optional[pd.DataFrame] = None
        self.ideal_df: Optional[pd.DataFrame] = None
        self.test_df: Optional[pd.DataFrame] = None
        self.chosen_ideals: Dict[str, str] = {}       # e.g. {"y1": "y42"}
        self.max_deviations: Dict[str, float] = {}    # e.g. {"y42": 0.4960}
        self.test_results: List[dict] = []             # list of mapping dicts
        self.engine = None                             # SQLAlchemy engine

    # ==================================================================
    # CSV loading
    # ==================================================================

    def load_csv(self, filepath: str) -> pd.DataFrame:
        """Load a CSV file into a pandas DataFrame.

        Parameters
        ----------
        filepath : str
            Absolute or relative path to the CSV file.

        Returns
        -------
        pd.DataFrame
            The loaded data.

        Raises
        ------
        FileLoadError
            If the file does not exist or cannot be parsed.
        DataValidationError
            If the resulting DataFrame is empty.
        """
        # Check whether the file actually exists on disk
        if not os.path.isfile(filepath):
            raise FileLoadError(
                f"CSV file not found: {filepath}", filepath=filepath
            )

        # Try to read the file with pandas
        try:
            df = pd.read_csv(filepath)
        except Exception as exc:
            raise FileLoadError(
                f"Failed to parse CSV file: {exc}", filepath=filepath
            ) from exc

        # Make sure the DataFrame is not empty (headers only, no data rows)
        if df.empty:
            raise DataValidationError(
                "Loaded DataFrame is empty.", column="all"
            )
        return df

    def load_all_data(self) -> None:
        """Load training, ideal, and test CSVs into DataFrames.

        This convenience method populates ``self.train_df``,
        ``self.ideal_df``, and ``self.test_df``, then runs structural
        validation on each one.

        Raises
        ------
        FileLoadError
            Propagated from :meth:`load_csv` if any file is missing.
        DataValidationError
            If column counts or names are unexpected.
        """
        # Load all three CSV files one after another
        self.train_df = self.load_csv(self.train_path)
        self.ideal_df = self.load_csv(self.ideal_path)
        self.test_df = self.load_csv(self.test_path)

        # Structural validation: do the DataFrames have the right columns?
        self._validate_training_data()
        self._validate_ideal_data()
        self._validate_test_data()

        # Print informational summary to the console
        print(
            f"[INFO] Loaded training data:  {self.train_df.shape[0]} rows, "
            f"{self.train_df.shape[1]} columns"
        )
        print(
            f"[INFO] Loaded ideal functions: {self.ideal_df.shape[0]} rows, "
            f"{self.ideal_df.shape[1]} columns"
        )
        print(
            f"[INFO] Loaded test data:       {self.test_df.shape[0]} rows, "
            f"{self.test_df.shape[1]} columns"
        )

    # ==================================================================
    # Validation helpers
    # ==================================================================

    def _validate_training_data(self) -> None:
        """Ensure the training DataFrame has the expected structure.

        Expected columns: x, y1, y2, y3, y4

        Raises
        ------
        DataValidationError
            If required columns are absent or data types are wrong.
        """
        required = {"x", "y1", "y2", "y3", "y4"}
        actual = set(self.train_df.columns)
        # Check whether every required column is present
        if not required.issubset(actual):
            raise DataValidationError(
                f"Training data must contain columns {required}; "
                f"found {actual}.",
                column=str(required - actual),
            )

    def _validate_ideal_data(self) -> None:
        """Ensure the ideal-functions DataFrame contains 51 columns (x + y1…y50).

        Raises
        ------
        DataValidationError
            If the expected 51 columns are not present.
        """
        if self.ideal_df.shape[1] != 51:
            raise DataValidationError(
                f"Ideal-function data must have 51 columns; "
                f"found {self.ideal_df.shape[1]}.",
            )

    def _validate_test_data(self) -> None:
        """Ensure the test DataFrame has columns ``x`` and ``y``.

        Raises
        ------
        DataValidationError
            If columns are missing.
        """
        required = {"x", "y"}
        actual = set(self.test_df.columns)
        if not required.issubset(actual):
            raise DataValidationError(
                f"Test data must contain columns {required}; "
                f"found {actual}.",
                column=str(required - actual),
            )

    # ==================================================================
    # Database operations
    # ==================================================================

    def init_database(self) -> None:
        """Create the SQLite database and all tables.

        Raises
        ------
        DatabaseError
            If the database engine cannot be created.
        """
        try:
            # create_database() from models.py creates the engine and
            # all three tables (training_data, ideal_functions, test_results)
            self.engine = create_database(self.db_path)
        except Exception as exc:
            raise DatabaseError(
                f"Could not create database: {exc}"
            ) from exc

    def save_training_data(self) -> None:
        """Insert all training rows into the ``training_data`` table.

        Iterates over every row of the training DataFrame, creates a
        TrainingData ORM object, and adds it to the database session.

        Raises
        ------
        DatabaseError
            On any SQLAlchemy / database error.
        """
        if self.train_df is None:
            raise DataValidationError("Training data has not been loaded yet.")
        try:
            # Open a session – think of it as a workspace for database operations.
            # The ``with`` block ensures the session is closed automatically.
            with Session(self.engine) as session:
                # Loop through each row of the DataFrame
                for _, row in self.train_df.iterrows():
                    # Create an ORM object (represents one table row)
                    record = TrainingData(
                        x=float(row["x"]),
                        y1=float(row["y1"]),
                        y2=float(row["y2"]),
                        y3=float(row["y3"]),
                        y4=float(row["y4"]),
                    )
                    # Add the object to the session (not yet written to disk!)
                    session.add(record)
                # Write all pending changes to the database at once
                session.commit()
            print("[INFO] Training data saved to database.")
        except DataValidationError:
            raise
        except Exception as exc:
            raise DatabaseError(
                f"Failed to save training data: {exc}",
                table_name="training_data",
            ) from exc

    def save_ideal_functions(self) -> None:
        """Insert all ideal-function rows into the ``ideal_functions`` table.

        Raises
        ------
        DatabaseError
            On any SQLAlchemy / database error.
        """
        if self.ideal_df is None:
            raise DataValidationError(
                "Ideal-function data has not been loaded yet."
            )
        try:
            with Session(self.engine) as session:
                for _, row in self.ideal_df.iterrows():
                    # Create ORM object with the x-value
                    record = IdealFunction(x=float(row["x"]))
                    # Set all 50 y-columns dynamically (y1 through y50)
                    for i in range(1, 51):
                        setattr(record, f"y{i}", float(row[f"y{i}"]))
                    session.add(record)
                session.commit()
            print("[INFO] Ideal functions saved to database.")
        except DataValidationError:
            raise
        except Exception as exc:
            raise DatabaseError(
                f"Failed to save ideal functions: {exc}",
                table_name="ideal_functions",
            ) from exc

    def save_test_results(self) -> None:
        """Insert mapped test results into the ``test_results`` table.

        Raises
        ------
        DatabaseError
            On any SQLAlchemy / database error.
        """
        if not self.test_results:
            print("[WARNING] No test results to save.")
            return
        try:
            with Session(self.engine) as session:
                for res in self.test_results:
                    # Save each mapping result as a TestResult object
                    record = TestResult(
                        x=float(res["x"]),
                        y=float(res["y"]),
                        delta_y=float(res["delta_y"]),
                        ideal_function_no=str(res["ideal_function_no"]),
                    )
                    session.add(record)
                session.commit()
            print(
                f"[INFO] {len(self.test_results)} test results saved to "
                f"database."
            )
        except Exception as exc:
            raise DatabaseError(
                f"Failed to save test results: {exc}",
                table_name="test_results",
            ) from exc

    # ==================================================================
    # Core analysis: choosing ideal functions (least-square criterion)
    # ==================================================================

    def choose_ideal_functions(self) -> Dict[str, str]:
        """Select the four ideal functions that best fit the training data.

        Algorithm:
        For each of the four training columns (y1 … y4), compute the
        sum of squared errors (SSE) against every one of the fifty
        ideal-function columns.  The ideal function with the smallest
        SSE is chosen as the best fit.

        Mathematically:  SSE_k = sum( (y_train - y_ideal_k)^2 )

        Returns
        -------
        dict
            Mapping ``{training_col: ideal_col}`` for the four best fits.

        Raises
        ------
        DataValidationError
            If data has not been loaded yet.
        """
        if self.train_df is None or self.ideal_df is None:
            raise DataValidationError(
                "Data must be loaded before choosing ideal functions."
            )

        training_cols = ["y1", "y2", "y3", "y4"]
        ideal_cols = [f"y{i}" for i in range(1, 51)]

        # Rename columns before merging to avoid name collisions.
        # Without renaming, training-y1 and ideal-y1 would clash.
        train_renamed = self.train_df.rename(
            columns={c: f"{c}_train" for c in training_cols}
        )
        ideal_renamed = self.ideal_df.rename(
            columns={c: f"{c}_ideal" for c in ideal_cols}
        )

        # Merge the two DataFrames on the x column so that for each
        # x-value, both training and ideal values sit in the same row.
        merged = pd.merge(train_renamed, ideal_renamed, on="x")

        chosen: Dict[str, str] = {}

        # For each of the 4 training functions, find the best ideal function
        for t_col in training_cols:
            best_ideal = None
            best_sse = float("inf")  # Start with infinity (will be beaten)

            # Try all 50 ideal functions
            for i_col in ideal_cols:
                t_name = f"{t_col}_train"
                i_name = f"{i_col}_ideal"

                # Calculate SSE: sum of all (training - ideal)^2 values
                sse = np.sum((merged[t_name] - merged[i_name]) ** 2)

                # If this SSE is smaller than the current best, remember it
                if sse < best_sse:
                    best_sse = sse
                    best_ideal = i_col

            # Store the best ideal function for this training function
            chosen[t_col] = best_ideal
            print(
                f"[INFO] Training {t_col} → Ideal {best_ideal} "
                f"(SSE = {best_sse:.4f})"
            )

        # Save the result as an instance attribute
        self.chosen_ideals = chosen

        # Compute maximum deviations (needed as threshold basis for mapping)
        self._compute_max_deviations()
        return chosen

    def _compute_max_deviations(self) -> None:
        """Compute the maximum absolute deviation between each training
        function and its chosen ideal function.

        These values serve as the threshold basis for test-data mapping:
        a test point may only be assigned if its deviation is
        <= max_deviation * sqrt(2).

        The result is stored in ``self.max_deviations`` as
        ``{ideal_col: max_dev}``.
        """
        training_cols = ["y1", "y2", "y3", "y4"]
        ideal_cols = [f"y{i}" for i in range(1, 51)]

        # Same merge logic as in choose_ideal_functions()
        train_renamed = self.train_df.rename(
            columns={c: f"{c}_train" for c in training_cols}
        )
        ideal_renamed = self.ideal_df.rename(
            columns={c: f"{c}_ideal" for c in ideal_cols}
        )
        merged = pd.merge(train_renamed, ideal_renamed, on="x")

        # For each chosen (training, ideal) pair, compute the maximum
        # absolute deviation across all x-points
        for t_col, i_col in self.chosen_ideals.items():
            t_name = f"{t_col}_train"
            i_name = f"{i_col}_ideal"
            # Absolute difference at every x-point
            deviations = np.abs(merged[t_name] - merged[i_name])
            # Keep the maximum of all those differences
            self.max_deviations[i_col] = float(deviations.max())
            print(
                f"[INFO] Max deviation for {i_col}: "
                f"{self.max_deviations[i_col]:.6f}"
            )

    # ==================================================================
    # Core analysis: mapping test data
    # ==================================================================

    def map_test_data(self) -> List[dict]:
        """Map each test point to a chosen ideal function (if possible).

        Criterion (from the assignment specification):
        A test point ``(x_test, y_test)`` is assigned to an ideal
        function if the absolute deviation
        ``|y_test - y_ideal(x_test)|`` does not exceed
        ``max_train_deviation * sqrt(2)`` for that ideal function.

        If a point matches multiple functions, the one with the smallest
        deviation is used.

        Returns
        -------
        list[dict]
            Each dict has keys ``x``, ``y``, ``delta_y``,
            ``ideal_function_no``.

        Raises
        ------
        DataValidationError
            If prerequisite data is missing.
        """
        if self.test_df is None or not self.chosen_ideals:
            raise DataValidationError(
                "Test data and ideal-function selection must be available "
                "before mapping."
            )

        results: List[dict] = []

        # Build a fast lookup table: {ideal_col: {x: y}}
        ideal_y_lookup = self._build_ideal_lookup()

        # Go through each test point one by one
        for _, row in self.test_df.iterrows():
            x_val = float(row["x"])
            y_val = float(row["y"])

            # Try to find the best matching ideal function
            best_match = self._find_best_match(
                x_val, y_val, ideal_y_lookup
            )

            # Only include successfully mapped points in the result list
            if best_match is not None:
                results.append(best_match)

        # Store results as an instance attribute
        self.test_results = results
        print(
            f"[INFO] {len(results)} of {len(self.test_df)} test points "
            f"mapped successfully."
        )
        return results

    def _build_ideal_lookup(self) -> Dict[str, Dict[float, float]]:
        """Build a fast lookup ``{ideal_col: {x_value: y_value}}``.

        Example: lookup["y42"][5.0] returns the y-value of ideal
        function y42 at x = 5.0.

        Returns
        -------
        dict
            Nested dict for O(1) y-value retrieval by column and x.
        """
        lookup: Dict[str, Dict[float, float]] = {}
        for i_col in self.chosen_ideals.values():
            # For each chosen ideal function, create a dict {x: y}
            col_data = dict(
                zip(self.ideal_df["x"], self.ideal_df[i_col])
            )
            lookup[i_col] = col_data
        return lookup

    def _find_best_match(
        self,
        x_val: float,
        y_val: float,
        ideal_y_lookup: Dict[str, Dict[float, float]],
    ) -> Optional[dict]:
        """Try to assign a single test point to one of the chosen ideal
        functions.

        Parameters
        ----------
        x_val : float
            x-coordinate of the test point.
        y_val : float
            y-coordinate of the test point.
        ideal_y_lookup : dict
            Pre-built lookup from :meth:`_build_ideal_lookup`.

        Returns
        -------
        dict or None
            Mapping result if a match is found; ``None`` otherwise.

        Raises
        ------
        FunctionMappingError
            Logged internally when no ideal function matches.
        """
        best_result = None
        best_deviation = float("inf")  # Start with infinity
        sqrt2 = math.sqrt(2)           # approximately 1.41421356

        # Try all chosen ideal functions
        for i_col, y_lookup in ideal_y_lookup.items():
            # Find the y-value of the ideal function at the test point's x
            y_ideal = self._lookup_y_value(x_val, y_lookup)
            if y_ideal is None:
                # No matching x-value found in the ideal data
                continue

            # Calculate absolute deviation: |y_test - y_ideal|
            deviation = abs(y_val - y_ideal)

            # Threshold: maximum training deviation * sqrt(2)
            threshold = self.max_deviations[i_col] * sqrt2

            # Check: is the deviation within the threshold
            # AND smaller than the current best deviation?
            if deviation <= threshold and deviation < best_deviation:
                best_deviation = deviation
                best_result = {
                    "x": x_val,
                    "y": y_val,
                    "delta_y": deviation,
                    "ideal_function_no": i_col,
                }

        # If no match was found, raise and internally catch the exception.
        # This is an expected case (not a bug), so we handle it silently.
        if best_result is None:
            try:
                raise FunctionMappingError(
                    "Test point could not be mapped to any ideal function.",
                    x_value=x_val,
                    y_value=y_val,
                )
            except FunctionMappingError:
                # Expected for points outside the tolerance band;
                # silently skip
                pass

        return best_result

    @staticmethod
    def _lookup_y_value(
        x_val: float, y_lookup: Dict[float, float]
    ) -> Optional[float]:
        """Retrieve the y-value for a given x from the lookup dict.

        Performs exact matching first, then falls back to a
        nearest-neighbour search to handle floating-point imprecision.

        Why is this needed?
        Floating-point numbers are often not exactly equal even when
        they should be (e.g. 2.0 vs 2.0000000001).  The fallback
        handles this gracefully.

        Parameters
        ----------
        x_val : float
            The x-coordinate to look up.
        y_lookup : dict
            ``{x: y}`` mapping built from ideal-function data.

        Returns
        -------
        float or None
            The y-value if found; ``None`` if no close match exists.
        """
        # Attempt 1: exact key lookup (fastest)
        if x_val in y_lookup:
            return y_lookup[x_val]

        # Attempt 2: nearest-neighbour fallback for floating-point tolerance
        x_keys = np.array(list(y_lookup.keys()))
        idx = np.argmin(np.abs(x_keys - x_val))

        # Only accept if the nearest x-value is less than 0.15 away
        if abs(x_keys[idx] - x_val) < 0.15:
            return y_lookup[x_keys[idx]]

        # No suitable x-value found
        return None

    # ==================================================================
    # Full pipeline convenience method
    # ==================================================================

    def run(self) -> None:
        """Execute the full processing pipeline end-to-end.

        Steps
        -----
        1. Load all CSV data.
        2. Initialise and populate the SQLite database.
        3. Choose the four best ideal functions.
        4. Map test data and persist results.

        Raises
        ------
        DataProcessingError
            Any project-specific error is propagated with context.
        """
        print("=" * 60)
        print("  STEP 1: Loading CSV data")
        print("=" * 60)
        self.load_all_data()

        print("\n" + "=" * 60)
        print("  STEP 2: Creating database and inserting data")
        print("=" * 60)
        self.init_database()
        self.save_training_data()
        self.save_ideal_functions()

        print("\n" + "=" * 60)
        print("  STEP 3: Choosing best ideal functions (Least-Square)")
        print("=" * 60)
        self.choose_ideal_functions()

        print("\n" + "=" * 60)
        print("  STEP 4: Mapping test data to ideal functions")
        print("=" * 60)
        self.map_test_data()
        self.save_test_results()
