"""
main.py
=======
Entry point for the function-fitting application.

This script orchestrates the complete pipeline:

1. Load training, ideal-function, and test CSV data.
2. Store all data in a SQLite database via SQLAlchemy.
3. Select the four best-fitting ideal functions using the
   least-square criterion.
4. Map test data to the chosen ideal functions (threshold:
   ``max_train_deviation * sqrt(2)``).
5. Persist mapping results to the database.
6. Generate interactive Bokeh visualisations.

Usage::

    python main.py

All output files (database + HTML plots) are written to the current
working directory.

Requirements::

    pip install pandas numpy sqlalchemy bokeh
"""

import sys

# Import the project's own modules
from data_handler import DataHandler       # Business logic (loading, analysis, DB)
from visualization import Visualizer       # Bokeh plot generation
from exceptions import DataProcessingError # Base exception for error handling


def main() -> None:
    """Run the full function-fitting pipeline.

    The workflow is split into two main blocks:
    1. Data processing (DataHandler) – may raise project-specific errors
    2. Visualisation (Visualizer) – errors here do not affect the data

    Raises
    ------
    DataProcessingError
        Re-raised after printing context so that a non-zero exit code
        signals failure.
    SystemExit
        On unexpected errors not covered by the custom hierarchy.
    """
    # --- Configuration: file paths and database path --------------------
    TRAIN_CSV = "train.csv"              # 4 training functions
    IDEAL_CSV = "ideal.csv"              # 50 candidate ideal functions
    TEST_CSV = "test.csv"                # Test data for mapping
    DB_PATH = "sqlite:///assignment.db"  # SQLite database file

    # --- Data processing (Steps 1–4) ------------------------------------
    try:
        # Create DataHandler instance – it encapsulates all the logic
        handler = DataHandler(
            train_path=TRAIN_CSV,
            ideal_path=IDEAL_CSV,
            test_path=TEST_CSV,
            db_path=DB_PATH,
        )
        # The run() method executes all steps in sequence:
        # load CSVs → create DB → choose ideal functions → map test data
        handler.run()

    except DataProcessingError as exc:
        # Project-specific error → print message and exit
        print(f"\n[ERROR] {exc}")
        sys.exit(1)  # Exit code 1 = controlled error
    except Exception as exc:
        # Unexpected error → exit with a different code
        print(f"\n[UNEXPECTED ERROR] {exc}")
        sys.exit(2)  # Exit code 2 = unexpected error

    # --- Visualisation (Step 5) ------------------------------------------
    print("\n" + "=" * 60)
    print("  STEP 5: Creating Bokeh visualizations")
    print("=" * 60)

    try:
        # Create Visualizer instance – receives all data from the handler
        viz = Visualizer(
            train_df=handler.train_df,
            ideal_df=handler.ideal_df,
            test_df=handler.test_df,
            chosen_ideals=handler.chosen_ideals,
            max_deviations=handler.max_deviations,
            test_results=handler.test_results,
        )
        # Generate all three plots and save them as HTML files
        viz.create_all_plots()

    except Exception as exc:
        # Visualisation errors are not critical – the data has already
        # been processed and saved successfully
        print(f"\n[WARNING] Visualization failed: {exc}")
        print("Data processing completed successfully; plots could not "
              "be generated.")

    # --- Summary of results ----------------------------------------------
    print("\n" + "=" * 60)
    print("  SUMMARY")
    print("=" * 60)
    print(f"  Chosen ideal functions:")
    for t_col, i_col in handler.chosen_ideals.items():
        print(f"    Training {t_col}  →  Ideal {i_col}")
    print(f"  Test points mapped:  {len(handler.test_results)} "
          f"of {len(handler.test_df)}")
    print(f"  Database:            assignment.db")
    print(f"  Plots:               plot_training_vs_ideal.html")
    print(f"                       plot_test_mapping.html")
    print(f"                       plot_all_data.html")
    print("=" * 60)


# Standard Python idiom: only run main() when this script is executed
# directly (not when it is imported as a module by another script)
if __name__ == "__main__":
    main()
