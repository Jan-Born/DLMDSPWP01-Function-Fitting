"""
models.py
=========
SQLAlchemy ORM models for the function-fitting database.

This module defines the relational schema used to persist training data,
ideal functions, and test-data mapping results in a SQLite database.
The design follows the *Declarative Mapping* style of SQLAlchemy 2.0.

What is an ORM (Object-Relational Mapper)?
- Instead of writing raw SQL, you define Python classes that automatically
  correspond to database tables.
- Each instance of a class represents one row in the table.
- SQLAlchemy translates between Python objects and SQL behind the scenes.

Class hierarchy (demonstrates the required inheritance)
-------------------------------------------------------
``Base`` (SQLAlchemy declarative base – creates tables)
 └── ``BaseData``        – abstract mixin providing a shared ``x`` column
      ├── ``TrainingData``  – stores the four training functions
      ├── ``IdealFunction`` – stores the fifty candidate ideal functions
      └── ``TestResult``    – stores mapped test points with deviations

The ``BaseData`` mixin demonstrates **inheritance** as required by the
assignment specification.
"""

from sqlalchemy import Column, Float, Integer, String, create_engine
from sqlalchemy.orm import DeclarativeBase, Session


# ==========================================================================
# Declarative Base – foundation for all ORM models
# ==========================================================================

class Base(DeclarativeBase):
    """SQLAlchemy 2.0-style declarative base for all ORM models.

    Every table class must inherit from this (directly or indirectly)
    so that SQLAlchemy registers it and can create the corresponding
    database table.
    """
    pass


# ==========================================================================
# Abstract mixin – demonstrates inheritance (assignment requirement)
# ==========================================================================

class BaseData:
    """Abstract mixin that provides the shared ``x`` column.

    Why a mixin?
    - Every table in this project uses x-values as a common axis.
    - Instead of repeating the column definition in every class, we
      define it once here and let all table classes inherit it.
    - This satisfies the assignment requirement: "at least one inheritance".

    Note: BaseData has no ``__tablename__`` attribute, so it does NOT
    create its own table – it is a pure mixin that only contributes
    the x column to its subclasses.

    Attributes
    ----------
    x : float
        The independent-variable value shared across all datasets.
    """

    # This column is inherited by all subclasses and appears in every table
    x = Column(Float, nullable=False)


# ==========================================================================
# Concrete table models – each one maps to a real database table
# ==========================================================================

class TrainingData(BaseData, Base):
    """ORM model for the training-data table (5 columns + auto-id).

    Table layout in the database::

        id | x | y1_training | y2_training | y3_training | y4_training

    - ``id`` is auto-incremented (primary key)
    - ``x`` is inherited from ``BaseData`` (inheritance in action!)
    - ``y1`` through ``y4`` store the four training function values

    Attributes
    ----------
    id : int
        Auto-incremented primary key.
    x : float
        Shared x-value (inherited from ``BaseData``).
    y1 … y4 : float
        Dependent-variable values of the four training functions.
    """

    # This string becomes the actual table name in the SQLite database
    __tablename__ = "training_data"

    # Primary key – auto-incremented integer, unique for each row
    id = Column(Integer, primary_key=True, autoincrement=True)

    # The four training function columns.
    # First argument (e.g. "y1_training") is the actual column name in
    # the database; the Python attribute name is y1, y2, etc.
    y1 = Column("y1_training", Float, nullable=False)
    y2 = Column("y2_training", Float, nullable=False)
    y3 = Column("y3_training", Float, nullable=False)
    y4 = Column("y4_training", Float, nullable=False)

    def __repr__(self) -> str:
        """Return a readable representation of this object (useful for debugging)."""
        return (
            f"<TrainingData(x={self.x}, y1={self.y1}, y2={self.y2}, "
            f"y3={self.y3}, y4={self.y4})>"
        )


class IdealFunction(BaseData, Base):
    """ORM model for the ideal-functions table (51 columns + auto-id).

    The first column holds the shared x-values; the remaining fifty
    columns store y-values for each candidate ideal function.

    Attributes
    ----------
    id : int
        Auto-incremented primary key.
    x : float
        Shared x-value (inherited from ``BaseData``).
    y1 … y50 : float
        Dependent-variable values for each of the 50 ideal functions.
    """

    __tablename__ = "ideal_functions"

    id = Column(Integer, primary_key=True, autoincrement=True)

    # Dynamically create 50 y-columns (y1 through y50).
    # Instead of writing 50 lines by hand, we use a loop.
    # vars() returns the local namespace dictionary, into which we
    # insert each column as a class attribute.
    for _i in range(1, 51):
        vars()[f"y{_i}"] = Column(f"y{_i}_ideal", Float, nullable=False)

    def __repr__(self) -> str:
        return f"<IdealFunction(x={self.x}, id={self.id})>"


class TestResult(BaseData, Base):
    """ORM model for the test-data mapping results (4 columns + auto-id).

    Each row represents a test point that was successfully mapped to
    one of the four chosen ideal functions.

    Table layout::

        id | x | y_test | delta_y | ideal_function_no

    Attributes
    ----------
    id : int
        Auto-incremented primary key.
    x : float
        x-value of the test point (inherited from ``BaseData``).
    y : float
        y-value of the test point.
    delta_y : float
        Absolute deviation between the test y-value and the ideal
        function's y-value at this x.
    ideal_function_no : str
        Identifier of the matched ideal function (e.g. ``"y42"``).
    """

    __tablename__ = "test_results"

    id = Column(Integer, primary_key=True, autoincrement=True)
    # Database column name is "y_test"; the Python attribute is just "y"
    y = Column("y_test", Float, nullable=False)
    delta_y = Column("delta_y", Float, nullable=False)
    # String column for the function name (e.g. "y42"), max 10 characters
    ideal_function_no = Column("ideal_function_no", String(10), nullable=False)

    def __repr__(self) -> str:
        return (
            f"<TestResult(x={self.x}, y={self.y}, delta_y={self.delta_y}, "
            f"ideal_func={self.ideal_function_no})>"
        )


# ==========================================================================
# Helper function: create the database and all tables
# ==========================================================================

def create_database(db_path: str = "sqlite:///assignment.db"):
    """Create the SQLite database and all tables defined above.

    On every call the existing tables are dropped (drop_all) and
    recreated (create_all) to ensure a clean starting state.

    Parameters
    ----------
    db_path : str
        SQLAlchemy connection string.  Defaults to a local SQLite file
        named ``assignment.db``.

    Returns
    -------
    engine : sqlalchemy.engine.Engine
        The engine instance bound to the new (or existing) database.
    """
    # Create the engine – this is the connection to the database.
    # echo=False suppresses SQL statement logging to the console.
    engine = create_engine(db_path, echo=False)

    # Drop all existing tables (ensures a fresh start on every run)
    Base.metadata.drop_all(engine)

    # Create all tables that are defined by the ORM model classes above
    Base.metadata.create_all(engine)

    return engine
