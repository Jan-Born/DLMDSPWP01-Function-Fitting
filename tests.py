"""
tests.py
========
Unit tests for the function-fitting application.

This module uses Python's built-in ``unittest`` framework to verify
the correctness of all major components:

- Custom exception hierarchy
- CSV data loading and validation
- Database creation and ORM model insertion
- Ideal-function selection (least-square criterion)
- Test-data mapping logic
- Edge cases and error handling

Run with::

    python -m pytest tests.py -v

or::

    python -m unittest tests -v
"""

import math
import os
import tempfile
import unittest

import numpy as np
import pandas as pd
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import Session

from exceptions import (
    DataProcessingError,
    DataValidationError,
    DatabaseError,
    FileLoadError,
    FunctionMappingError,
)
from models import (
    Base,
    IdealFunction,
    TestResult,
    TrainingData,
    create_database,
)
from data_handler import DataHandler


# ======================================================================
# Test fixtures / helpers
# ======================================================================

def _make_csv(path: str, content: str) -> str:
    """Write a CSV string to *path* and return the path."""
    with open(path, "w") as fh:
        fh.write(content)
    return path


class _TempDirMixin:
    """Mixin that creates a temporary directory for each test case."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.mkdtemp()

    def _path(self, name: str) -> str:
        return os.path.join(self._tmpdir, name)


# ======================================================================
# 1. Exception hierarchy tests
# ======================================================================

class TestExceptions(unittest.TestCase):
    """Verify custom exception classes, inheritance, and string output."""

    def test_base_exception_inherits_from_exception(self):
        """DataProcessingError must be a subclass of Exception."""
        self.assertTrue(issubclass(DataProcessingError, Exception))

    def test_child_exceptions_inherit_from_base(self):
        """All project exceptions must inherit from DataProcessingError."""
        for cls in (FileLoadError, DatabaseError,
                    DataValidationError, FunctionMappingError):
            with self.subTest(cls=cls.__name__):
                self.assertTrue(issubclass(cls, DataProcessingError))

    def test_file_load_error_string_representation(self):
        """FileLoadError should include the filepath in its string."""
        err = FileLoadError("Cannot open file", filepath="/tmp/missing.csv")
        self.assertIn("/tmp/missing.csv", str(err))

    def test_database_error_string_representation(self):
        """DatabaseError should include the table name in its string."""
        err = DatabaseError("Insert failed", table_name="training_data")
        self.assertIn("training_data", str(err))

    def test_function_mapping_error_values(self):
        """FunctionMappingError should store x and y values."""
        err = FunctionMappingError("No match", x_value=1.5, y_value=3.7)
        self.assertEqual(err.x_value, 1.5)
        self.assertEqual(err.y_value, 3.7)

    def test_base_error_without_details(self):
        """DataProcessingError with no details should omit the suffix."""
        err = DataProcessingError("Simple error")
        self.assertEqual(str(err), "Simple error")

    def test_base_error_with_details(self):
        """DataProcessingError with details should include them."""
        err = DataProcessingError("Error occurred", details="col=y1")
        self.assertIn("col=y1", str(err))


# ======================================================================
# 2. CSV loading tests
# ======================================================================

class TestCSVLoading(_TempDirMixin, unittest.TestCase):
    """Verify CSV loading, validation, and error handling."""

    def test_load_valid_csv(self):
        """A well-formed CSV should be loaded without errors."""
        path = _make_csv(self._path("ok.csv"), "x,y\n1.0,2.0\n3.0,4.0\n")
        handler = DataHandler(path, path, path)
        df = handler.load_csv(path)
        self.assertEqual(len(df), 2)
        self.assertIn("x", df.columns)

    def test_load_missing_file_raises(self):
        """Loading a non-existent file should raise FileLoadError."""
        handler = DataHandler("nope.csv", "nope.csv", "nope.csv")
        with self.assertRaises(FileLoadError):
            handler.load_csv("/does/not/exist.csv")

    def test_load_empty_csv_raises(self):
        """An empty CSV (headers only, no rows) should raise
        DataValidationError."""
        path = _make_csv(self._path("empty.csv"), "x,y\n")
        handler = DataHandler(path, path, path)
        with self.assertRaises(DataValidationError):
            handler.load_csv(path)

    def test_validation_training_columns(self):
        """Training data with wrong columns should raise DataValidationError."""
        train_csv = _make_csv(
            self._path("train.csv"), "x,y1,y2\n1,2,3\n"
        )
        ideal_csv = _make_csv(
            self._path("ideal.csv"),
            "x," + ",".join(f"y{i}" for i in range(1, 51)) + "\n"
            + "1," + ",".join("0" for _ in range(50)) + "\n"
        )
        test_csv = _make_csv(self._path("test.csv"), "x,y\n1,2\n")
        handler = DataHandler(train_csv, ideal_csv, test_csv)
        with self.assertRaises(DataValidationError):
            handler.load_all_data()


# ======================================================================
# 3. Database / ORM tests
# ======================================================================

class TestDatabase(_TempDirMixin, unittest.TestCase):
    """Verify database creation, table existence, and ORM insertions."""

    def test_create_database_creates_tables(self):
        """All three tables should exist after create_database()."""
        db_path = f"sqlite:///{self._path('test.db')}"
        engine = create_database(db_path)
        inspector = inspect(engine)
        tables = inspector.get_table_names()
        self.assertIn("training_data", tables)
        self.assertIn("ideal_functions", tables)
        self.assertIn("test_results", tables)

    def test_training_data_insert_and_query(self):
        """A TrainingData row should round-trip through the database."""
        db_path = f"sqlite:///{self._path('test.db')}"
        engine = create_database(db_path)
        with Session(engine) as session:
            session.add(TrainingData(x=1.0, y1=2.0, y2=3.0, y3=4.0, y4=5.0))
            session.commit()
        with Session(engine) as session:
            rows = session.query(TrainingData).all()
            self.assertEqual(len(rows), 1)
            self.assertAlmostEqual(rows[0].x, 1.0)
            self.assertAlmostEqual(rows[0].y1, 2.0)

    def test_test_result_insert_and_query(self):
        """A TestResult row should round-trip through the database."""
        db_path = f"sqlite:///{self._path('test.db')}"
        engine = create_database(db_path)
        with Session(engine) as session:
            session.add(
                TestResult(x=5.0, y=6.0, delta_y=0.3,
                           ideal_function_no="y42")
            )
            session.commit()
        with Session(engine) as session:
            rows = session.query(TestResult).all()
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0].ideal_function_no, "y42")

    def test_ideal_function_insert(self):
        """An IdealFunction row with all 50 y-columns should persist."""
        db_path = f"sqlite:///{self._path('test.db')}"
        engine = create_database(db_path)
        with Session(engine) as session:
            record = IdealFunction(x=0.0)
            for i in range(1, 51):
                setattr(record, f"y{i}", float(i))
            session.add(record)
            session.commit()
        with Session(engine) as session:
            rows = session.query(IdealFunction).all()
            self.assertEqual(len(rows), 1)
            self.assertAlmostEqual(rows[0].y1, 1.0)
            self.assertAlmostEqual(rows[0].y50, 50.0)


# ======================================================================
# 4. Ideal-function selection tests
# ======================================================================

class TestIdealFunctionSelection(_TempDirMixin, unittest.TestCase):
    """Verify the least-square selection of ideal functions."""

    def _create_handler_with_synthetic_data(self):
        """Build a DataHandler with tiny synthetic CSVs where the best
        ideal function for each training column is known *a priori*."""
        xs = np.linspace(-5, 5, 20)

        # Training: y_k = k * x   (k = 1..4)
        train_rows = [",".join(["x", "y1", "y2", "y3", "y4"])]
        for x in xs:
            train_rows.append(
                f"{x},{1*x + np.random.normal(0,0.01)},"
                f"{2*x + np.random.normal(0,0.01)},"
                f"{3*x + np.random.normal(0,0.01)},"
                f"{4*x + np.random.normal(0,0.01)}"
            )
        train_csv = _make_csv(
            self._path("train.csv"), "\n".join(train_rows) + "\n"
        )

        # Ideal: y1 = 1*x, y2 = 2*x, y3 = 3*x, y4 = 4*x, rest = noise
        header = "x," + ",".join(f"y{i}" for i in range(1, 51))
        ideal_rows = [header]
        for x in xs:
            vals = [str(x)]
            for i in range(1, 51):
                if i <= 4:
                    vals.append(str(i * x))
                else:
                    vals.append(str(100 * np.random.randn()))
            ideal_rows.append(",".join(vals))
        ideal_csv = _make_csv(
            self._path("ideal.csv"), "\n".join(ideal_rows) + "\n"
        )

        # Test data: points on y = 2*x (should map to y2)
        test_rows = ["x,y"]
        for x in [-3.0, 0.0, 3.0]:
            test_rows.append(f"{x},{2*x + 0.01}")
        test_csv = _make_csv(
            self._path("test.csv"), "\n".join(test_rows) + "\n"
        )

        db_path = f"sqlite:///{self._path('test.db')}"
        handler = DataHandler(train_csv, ideal_csv, test_csv, db_path)
        return handler

    def test_correct_ideal_selected(self):
        """Each training function should be matched to its exact ideal."""
        handler = self._create_handler_with_synthetic_data()
        handler.load_all_data()
        handler.init_database()
        chosen = handler.choose_ideal_functions()
        self.assertEqual(chosen["y1"], "y1")
        self.assertEqual(chosen["y2"], "y2")
        self.assertEqual(chosen["y3"], "y3")
        self.assertEqual(chosen["y4"], "y4")

    def test_four_functions_selected(self):
        """Exactly four ideal functions must be chosen."""
        handler = self._create_handler_with_synthetic_data()
        handler.load_all_data()
        handler.init_database()
        chosen = handler.choose_ideal_functions()
        self.assertEqual(len(chosen), 4)


# ======================================================================
# 5. Test-data mapping tests
# ======================================================================

class TestMapping(_TempDirMixin, unittest.TestCase):
    """Verify the test-point mapping with threshold sqrt(2)."""

    def _create_handler(self):
        """Set up a handler with known data for mapping verification."""
        # 21 points (odd number) ensures x=0.0 is included in the grid,
        # which is needed because the test points below use x=0.0.
        xs = np.linspace(-5, 5, 21)

        train_rows = [",".join(["x", "y1", "y2", "y3", "y4"])]
        for x in xs:
            # Small noise ensures max_deviation > 0, so the threshold
            # D_k * sqrt(2) is non-zero and close points can be mapped.
            noise = np.random.normal(0, 0.01)
            train_rows.append(f"{x},{x+noise},{2*x+noise},{3*x+noise},{4*x+noise}")
        train_csv = _make_csv(
            self._path("train.csv"), "\n".join(train_rows) + "\n"
        )

        header = "x," + ",".join(f"y{i}" for i in range(1, 51))
        ideal_rows = [header]
        for x in xs:
            vals = [str(x)]
            for i in range(1, 51):
                if i <= 4:
                    vals.append(str(i * x))
                else:
                    vals.append(str(999.0))
            ideal_rows.append(",".join(vals))
        ideal_csv = _make_csv(
            self._path("ideal.csv"), "\n".join(ideal_rows) + "\n"
        )

        # One very close point and one very far point
        test_csv = _make_csv(
            self._path("test.csv"), "x,y\n0.0,0.001\n0.0,999.0\n"
        )

        db_path = f"sqlite:///{self._path('test.db')}"
        return DataHandler(train_csv, ideal_csv, test_csv, db_path)

    def test_close_point_is_mapped(self):
        """A test point very close to an ideal function should be mapped."""
        handler = self._create_handler()
        handler.load_all_data()
        handler.init_database()
        handler.choose_ideal_functions()
        results = handler.map_test_data()
        mapped_y = [r["y"] for r in results]
        self.assertIn(0.001, mapped_y)

    def test_far_point_is_not_mapped(self):
        """A test point far from all ideal functions should not be mapped."""
        handler = self._create_handler()
        handler.load_all_data()
        handler.init_database()
        handler.choose_ideal_functions()
        results = handler.map_test_data()
        mapped_y = [r["y"] for r in results]
        self.assertNotIn(999.0, mapped_y)

    def test_deviation_is_correct(self):
        """The reported delta_y should equal |y_test − y_ideal|."""
        handler = self._create_handler()
        handler.load_all_data()
        handler.init_database()
        handler.choose_ideal_functions()
        results = handler.map_test_data()
        for r in results:
            if r["y"] == 0.001:
                # ideal y at x=0 is 0 for y1, so deviation = 0.001
                self.assertAlmostEqual(r["delta_y"], 0.001, places=3)


# ======================================================================
# 6. Lookup helper test
# ======================================================================

class TestLookup(unittest.TestCase):
    """Verify the static y-value lookup method."""

    def test_exact_match(self):
        """Exact x-key should return the corresponding y."""
        lookup = {1.0: 10.0, 2.0: 20.0, 3.0: 30.0}
        result = DataHandler._lookup_y_value(2.0, lookup)
        self.assertEqual(result, 20.0)

    def test_nearest_neighbour(self):
        """Slightly off x should still find the nearest entry."""
        lookup = {1.0: 10.0, 2.0: 20.0, 3.0: 30.0}
        result = DataHandler._lookup_y_value(2.05, lookup)
        self.assertEqual(result, 20.0)

    def test_too_far_returns_none(self):
        """An x-value far from all keys should return None."""
        lookup = {1.0: 10.0, 2.0: 20.0}
        result = DataHandler._lookup_y_value(100.0, lookup)
        self.assertIsNone(result)


# ======================================================================
# Run
# ======================================================================

if __name__ == "__main__":
    unittest.main(verbosity=2)