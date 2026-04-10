"""
visualization.py
================
Data visualisation using Bokeh (interactive HTML) and Matplotlib (static PNG).

This module creates:

1. **Interactive HTML plots** (Bokeh) – for exploratory analysis in the browser
2. **Static PNG images** (Matplotlib) – for inclusion in the written assignment

Three visualisations are produced:

- Training data vs. chosen ideal functions (2×2 grid)
- Test data mapping with deviation segments
- Complete data overview

The module uses ``bokeh.plotting`` for HTML and ``matplotlib.pyplot`` for PNG.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

# --- Bokeh imports (interactive HTML) ---
from bokeh.io import output_file, save
from bokeh.layouts import column, gridplot
from bokeh.models import (
    Band,
    ColumnDataSource,
    HoverTool,
    Legend,
    LegendItem,
    Range1d,
    Segment,
    Span,
)
from bokeh.palettes import Category10
from bokeh.plotting import figure

# --- Matplotlib imports (static PNG) ---
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend (no GUI window needed)
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Colour palette (shared between Bokeh and Matplotlib)
# ---------------------------------------------------------------------------
COLORS = Category10[10]

# Matplotlib-friendly colour list (same visual order as Bokeh)
MPL_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
              "#9467bd", "#8c564b", "#e377c2", "#7f7f7f"]


class Visualizer:
    """Creates Bokeh and Matplotlib visualisations for training, ideal,
    and test data.

    Parameters
    ----------
    train_df : pd.DataFrame
        Training data (columns: x, y1, y2, y3, y4).
    ideal_df : pd.DataFrame
        Ideal-function data (columns: x, y1 … y50).
    test_df : pd.DataFrame
        Test data (columns: x, y).
    chosen_ideals : dict
        ``{training_col: ideal_col}`` mapping.
    max_deviations : dict
        ``{ideal_col: max_abs_deviation}`` for each chosen ideal function.
    test_results : list[dict]
        Successfully mapped test data points.
    """

    def __init__(
        self,
        train_df: pd.DataFrame,
        ideal_df: pd.DataFrame,
        test_df: pd.DataFrame,
        chosen_ideals: Dict[str, str],
        max_deviations: Dict[str, float],
        test_results: List[dict],
    ) -> None:
        self.train_df = train_df
        self.ideal_df = ideal_df.sort_values("x").reset_index(drop=True)
        self.test_df = test_df
        self.chosen_ideals = chosen_ideals
        self.max_deviations = max_deviations
        self.test_results = test_results

    # ==================================================================
    # Plot 1: Training data vs. chosen ideal functions
    # ==================================================================

    def plot_training_vs_ideal(
        self, output_path: str = "plot_training_vs_ideal.html"
    ) -> None:
        """Create a 2×2 grid comparing each training function with its
        chosen ideal function (HTML + PNG).

        Axis ranges for the PNG:
        - y-axis: -50 to 50 for all subplots
        - x-axis: -5 to 5 for y1, y2, y3; 5 to 15 for y4
        """
        # --- Bokeh HTML (interactive) ---
        output_file(output_path, title="Training Data vs. Ideal Functions")

        plots = []
        training_cols = ["y1", "y2", "y3", "y4"]

        for idx, t_col in enumerate(training_cols):
            i_col = self.chosen_ideals[t_col]

            if t_col == "y4":
                x_range = Range1d(5, 15)
            else:
                x_range = Range1d(-5, 5)

            p = figure(
                title=f"Training {t_col} vs. Ideal {i_col}",
                x_axis_label="x",
                y_axis_label="y",
                x_range=x_range,
                y_range=Range1d(-50, 50),
                width=550,
                height=400,
                tools="pan,wheel_zoom,box_zoom,reset,save",
            )

            p.circle(
                self.train_df["x"],
                self.train_df[t_col],
                size=3,
                color=COLORS[idx],
                alpha=0.5,
                legend_label=f"Training {t_col}",
            )

            p.line(
                self.ideal_df["x"],
                self.ideal_df[i_col],
                line_width=2,
                color=COLORS[idx + 4],
                legend_label=f"Ideal {i_col}",
            )

            p.legend.location = "top_left"
            p.legend.click_policy = "hide"
            plots.append(p)

        grid = gridplot(
            [[plots[0], plots[1]], [plots[2], plots[3]]],
            merge_tools=False,
        )
        save(grid)
        print(f"[INFO] Saved training vs. ideal plot → {output_path}")

        # --- Matplotlib PNG (static) ---
        png_path = output_path.replace(".html", ".png")
        fig, axes = plt.subplots(2, 2, figsize=(12, 9))
        fig.suptitle("Training Data vs. Ideal Functions", fontsize=14,
                     fontweight="bold")

        for idx, t_col in enumerate(training_cols):
            i_col = self.chosen_ideals[t_col]
            ax = axes[idx // 2][idx % 2]

            # Training data as scatter
            ax.scatter(
                self.train_df["x"], self.train_df[t_col],
                s=8, color=MPL_COLORS[idx], alpha=0.5,
                label=f"Training {t_col}", zorder=2
            )
            # Ideal function as line
            ax.plot(
                self.ideal_df["x"], self.ideal_df[i_col],
                linewidth=2, color=MPL_COLORS[idx + 4],
                label=f"Ideal {i_col}", zorder=3
            )

            ax.set_title(f"Training {t_col} vs. Ideal {i_col}")
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            ax.set_ylim(-50, 50)

            # Custom x-range for y4
            if t_col == "y4":
                ax.set_xlim(5, 15)
            else:
                ax.set_xlim(-5, 5)

            ax.legend(fontsize=8, loc="upper left")
            ax.grid(True, alpha=0.3)

        plt.tight_layout()
        fig.savefig(png_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"[INFO] Saved PNG → {png_path}")

    # ==================================================================
    # Plot 2: Test data mapping with deviations
    # ==================================================================

    def plot_test_mapping(
        self, output_path: str = "plot_test_mapping.html"
    ) -> None:
        """Visualise how test points are assigned to ideal functions
        (HTML + PNG).
        """
        # --- Bokeh HTML ---
        output_file(output_path, title="Test Data Mapping")

        p = figure(
            title="Test Data Mapped to Chosen Ideal Functions",
            x_axis_label="x",
            y_axis_label="y",
            width=1000,
            height=600,
            tools="pan,wheel_zoom,box_zoom,reset,save,hover",
        )

        colour_map: Dict[str, str] = {}
        for idx, (t_col, i_col) in enumerate(self.chosen_ideals.items()):
            color = COLORS[idx]
            colour_map[i_col] = color
            p.line(
                self.ideal_df["x"],
                self.ideal_df[i_col],
                line_width=2,
                color=color,
                legend_label=f"Ideal {i_col}",
                alpha=0.7,
            )

        mapped_set = set((r["x"], r["y"]) for r in self.test_results)

        unmapped_x, unmapped_y = [], []
        for _, row in self.test_df.iterrows():
            if (row["x"], row["y"]) not in mapped_set:
                unmapped_x.append(row["x"])
                unmapped_y.append(row["y"])

        if unmapped_x:
            p.circle(unmapped_x, unmapped_y, size=7, color="grey",
                     alpha=0.4, legend_label="Unmapped test points")

        for result in self.test_results:
            i_col = result["ideal_function_no"]
            color = colour_map.get(i_col, "black")
            x_val, y_val = result["x"], result["y"]
            ideal_row = self.ideal_df.loc[
                (self.ideal_df["x"] - x_val).abs().idxmin()
            ]
            y_ideal = ideal_row[i_col]
            p.segment(x0=[x_val], y0=[y_val], x1=[x_val], y1=[y_ideal],
                      line_width=1.5, color=color, alpha=0.6)

        for idx, (t_col, i_col) in enumerate(self.chosen_ideals.items()):
            pts = [r for r in self.test_results
                   if r["ideal_function_no"] == i_col]
            if pts:
                p.circle([r["x"] for r in pts], [r["y"] for r in pts],
                         size=8, color=colour_map[i_col],
                         legend_label=f"Test → {i_col}", alpha=0.9)

        p.legend.location = "top_left"
        p.legend.click_policy = "hide"

        hover = p.select_one(HoverTool)
        if hover:
            hover.tooltips = [("x", "$x{0.00}"), ("y", "$y{0.00}")]

        save(p)
        print(f"[INFO] Saved test-mapping plot → {output_path}")

        # --- Matplotlib PNG ---
        png_path = output_path.replace(".html", ".png")
        fig, ax = plt.subplots(figsize=(12, 7))
        fig.suptitle("Test Data Mapped to Chosen Ideal Functions",
                     fontsize=14, fontweight="bold")

        mpl_colour_map: Dict[str, str] = {}
        for idx, (t_col, i_col) in enumerate(self.chosen_ideals.items()):
            c = MPL_COLORS[idx]
            mpl_colour_map[i_col] = c
            ax.plot(self.ideal_df["x"], self.ideal_df[i_col],
                    linewidth=2, color=c, alpha=0.7, label=f"Ideal {i_col}",
                    zorder=2)

        # Unmapped points
        if unmapped_x:
            ax.scatter(unmapped_x, unmapped_y, s=30, color="grey",
                       alpha=0.4, label="Unmapped", zorder=1)

        # Deviation segments and mapped points
        for result in self.test_results:
            i_col = result["ideal_function_no"]
            c = mpl_colour_map.get(i_col, "black")
            x_val, y_val = result["x"], result["y"]
            ideal_row = self.ideal_df.loc[
                (self.ideal_df["x"] - x_val).abs().idxmin()
            ]
            y_ideal = ideal_row[i_col]
            ax.plot([x_val, x_val], [y_val, y_ideal],
                    linewidth=1, color=c, alpha=0.5, zorder=3)

        for idx, (t_col, i_col) in enumerate(self.chosen_ideals.items()):
            pts = [r for r in self.test_results
                   if r["ideal_function_no"] == i_col]
            if pts:
                ax.scatter([r["x"] for r in pts], [r["y"] for r in pts],
                           s=50, color=mpl_colour_map[i_col],
                           label=f"Test → {i_col}", zorder=4, edgecolors="k",
                           linewidths=0.5)

        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_xlim(-15, 15)
        ax.set_ylim(-1000, 1000)
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        fig.savefig(png_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"[INFO] Saved PNG → {png_path}")

    # ==================================================================
    # Plot 3: All data overview
    # ==================================================================

    def plot_all_data(
        self, output_path: str = "plot_all_data.html"
    ) -> None:
        """Create a comprehensive overview with all four training
        functions, their ideal matches, and test data (HTML + PNG).
        """
        # --- Bokeh HTML ---
        output_file(output_path, title="Complete Data Overview")

        p = figure(
            title="Complete Overview: Training, Ideal Functions & Test Data",
            x_axis_label="x",
            y_axis_label="y",
            y_range=(-500, 500),
            x_range=(-10, 10),
            width=1100,
            height=650,
            tools="pan,wheel_zoom,box_zoom,reset,save",
        )

        training_cols = ["y1", "y2", "y3", "y4"]

        for idx, t_col in enumerate(training_cols):
            i_col = self.chosen_ideals[t_col]
            p.circle(self.train_df["x"], self.train_df[t_col], size=2,
                     color=COLORS[idx], alpha=0.3,
                     legend_label=f"Train {t_col}")
            p.line(self.ideal_df["x"], self.ideal_df[i_col], line_width=2,
                   color=COLORS[idx], legend_label=f"Ideal {i_col}")

        p.triangle(self.test_df["x"], self.test_df["y"], size=6,
                   color="red", alpha=0.7, legend_label="Test data")

        p.legend.location = "top_left"
        p.legend.click_policy = "hide"
        save(p)
        print(f"[INFO] Saved all-data overview plot → {output_path}")

        # --- Matplotlib PNG ---
        png_path = output_path.replace(".html", ".png")
        fig, ax = plt.subplots(figsize=(13, 7))
        fig.suptitle("Complete Overview: Training, Ideal Functions & Test Data",
                     fontsize=14, fontweight="bold")

        for idx, t_col in enumerate(training_cols):
            i_col = self.chosen_ideals[t_col]
            ax.scatter(self.train_df["x"], self.train_df[t_col], s=4,
                       color=MPL_COLORS[idx], alpha=0.3,
                       label=f"Train {t_col}", zorder=1)
            ax.plot(self.ideal_df["x"], self.ideal_df[i_col], linewidth=2,
                    color=MPL_COLORS[idx], label=f"Ideal {i_col}", zorder=2)

        ax.scatter(self.test_df["x"], self.test_df["y"], s=25,
                   color="red", alpha=0.7, marker="^",
                   label="Test data", zorder=3)

        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_xlim(-10, 10)
        ax.set_ylim(-500, 500)
        ax.legend(fontsize=7, loc="upper left", ncol=3)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        fig.savefig(png_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"[INFO] Saved PNG → {png_path}")

    # ==================================================================
    # Convenience: generate all plots
    # ==================================================================

    def create_all_plots(self) -> None:
        """Generate all three HTML + PNG plot files.

        Output files
        ------------
        - ``plot_training_vs_ideal.html`` / ``.png``
        - ``plot_test_mapping.html`` / ``.png``
        - ``plot_all_data.html`` / ``.png``
        """
        self.plot_training_vs_ideal()
        self.plot_test_mapping()
        self.plot_all_data()