import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def generate_single_hls_boxplot(model_results, model_name, save_path):
    """Generates a standalone, publication-ready box plot for a single model's

    relative prediction errors across all 6 HLS hardware targets.

    Parameters:
    -----------
    model_results : dict
        Dictionary where keys are target names (e.g., 'BRAM', 'DSP') and values
        are tuples/lists of (y_true, y_pred) arrays.
    model_name : str
        Name of the model (e.g., 'Proposed GNN' or 'Transformer') used for labels and colors.
    save_path : str
        File path to save the generated PDF graphic.
    """
    # Set academic plotting style for IEEE/ACM publications
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 11,
            "axes.labelsize": 12,
            "axes.titlesize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "grid.alpha": 0.3,
        }
    )

    # Automatically choose academic colors based on the model name
    color_map = {"Proposed GNN": "#1f77b4", "Transformer": "#ff7f0e"}
    plot_color = color_map.get(model_name, "#2ca02c")  # Default to green if unknown

    data_list = []

    # Process target data
    for target, (y_true, y_pred) in model_results.items():
        y_true = np.array(y_true).flatten()
        y_pred = np.array(y_pred).flatten()

        with np.errstate(divide="ignore", invalid="ignore"):
            errors = ((y_pred - y_true) / y_true) * 100
            errors = np.nan_to_num(errors, nan=0.0, posinf=0.0, neginf=0.0)

        for err in errors:
            data_list.append({"Target": target, "Error": err})

    df = pd.DataFrame(data_list)

    # Plot construction
    fig, ax = plt.subplots(figsize=(6, 4.5), dpi=300)

    # Create the standalone box plot
    sns.boxplot(
        data=df,
        x="Target",
        y="Error",
        color=plot_color,
        width=0.4,
        fliersize=1.5,
        linewidth=1.2,
        ax=ax
    )

    # Perfect prediction baseline reference
    ax.axhline(0, color="black", linestyle="--", linewidth=1.0, alpha=0.7)

    # Labels and text styling
    ax.set_xlabel("Hardware Target Attribute", fontweight="bold", labelpad=10)
    ax.set_ylabel(
        "Relative Prediction Error (%)", fontweight="bold", labelpad=10
    )
    ax.set_title(
        f"Error Distribution: {model_name}", fontweight="bold", pad=15
    )

    # Keep y-limits matching across both files so they are visually comparable!
    ax.set_ylim(-200, 200)

    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)
    sns.despine(trim=True)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"Successfully saved standalone plot to: {save_path}")


# ==========================================
# EXAMPLE USAGE: How to call it in your script
# ==========================================

def plot_rpe(y_true, y_pred, filepath,target_name="DSP", model_name="GNN"):
    """
    Plots the Relative Prediction Error (RPE) for hardware resource estimation.
    RPE = (Predicted - True) / True
    """
    # 1. Calculate Relative Error
    # We use a small epsilon to avoid division by zero if a resource count is 0
    epsilon = 1e-5
    relative_error = (y_pred - y_true) / (y_true + epsilon)
    
    # 2. Setup Plot
    plt.figure(figsize=(10, 6))
    sns.set_style("whitegrid")
    
    # 3. Create Scatter Plot
    # X-axis is the ground truth (on log scale often helps for hardware)
    # Y-axis is the relative error
    plt.scatter(y_true, relative_error, alpha=0.6, edgecolors='w', label='Exemplar Samples')
    
    # 4. Add "Zero Error" Reference Line
    plt.axhline(0, color='red', linestyle='--', linewidth=2, label='Perfect Prediction')
    
    # 5. Add Confidence Bands (Optional: e.g., +/- 20% error)
    plt.axhline(0.2, color='orange', linestyle=':', alpha=0.5, label='+/- 20% Error')
    plt.axhline(-0.2, color='orange', linestyle=':', alpha=0.5)
    
    # 6. Formatting
    plt.title(f'Relative Prediction Error (RPE) - {target_name} ({model_name})', fontsize=14)
    plt.xlabel(f'True {target_name} Count', fontsize=12)
    plt.ylabel('Relative Error: (Pred - True) / True', fontsize=12)
    plt.xscale('log')  # Hardware resources span orders of magnitude
    plt.legend()
    
    # Clean up the Y-axis to show percentage
    plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x:.0%}'))
    
    plt.tight_layout()
    file_path = f"rpe_{target_name.lower()}_{model_name.lower()}.png"
    plt.savefig(file_path, dpi=300, bbox_inches='tight')
    plt.show()
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def plot_rpe_boxplot(y_true, y_pred, feature_name, save_path=None):
    """
    Calculates Relative Percent Error (RPE) and plots it as a box plot 
    for multiple output features.
    
    Parameters:
    - y_true: numpy array of true values, shape (num_samples, num_features)
    - y_pred: numpy array of predicted values, shape (num_samples, num_features)
    - feature_names: list of strings containing the names of the 6 features
    - save_path: path to save the generated image (optional)
    """
    # Ensure inputs are numpy arrays
    y_true = np.array(y_true).flatten()
    y_pred = np.array(y_pred).flatten()
    
    # Avoid division by zero for true integer zero values by adding an epsilon
    epsilon = 1e-5
    
    # Calculate Relative Percent Error: ((Pred - True) / True) * 100
    rpe = ((y_pred - y_true) / (y_true + epsilon)) * 100
    
    # Create a simple DataFrame for Seaborn
    plot_df = pd.DataFrame({
        'Relative Percent Error (%)': rpe
    })
    
    # Initialize the matplotlib figure
    plt.figure(figsize=(6, 6))
    sns.set_theme(style="whitegrid")
    
    # Create the vertical boxplot for the single feature
    # showfliers=False keeps the chart clean if small integers create massive % outliers
    ax = sns.boxplot(
        y='Relative Percent Error (%)', 
        data=plot_df, 
        color='#4c72b0',  # Clean classic blue
        showfliers=False, 
        width=0.4
    )
    
    # Add a horizontal line at 0% error (Perfect Prediction)
    plt.axhline(y=0, color='red', linestyle='--', linewidth=1.5, label='Perfect Prediction')
    
    # Customize labels and titles using your feature's name
    plt.title(f'RPE Distribution: {feature_name}', fontsize=14, fontweight='bold', pad=15)
    plt.ylabel('Relative Percent Error (%)', fontsize=12, fontweight='bold')
    plt.xlabel(feature_name, fontsize=12, fontweight='bold', labelpad=10)
    
    # Remove the default X-axis tick markers since there's only one box
    plt.xticks([])
    plt.legend(loc='upper right')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(f"{save_path}/{feature_name}.png", dpi=300)
        print(f"Plot saved successfully to {save_path}")
        
    plt.show()
import numpy as np
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.pyplot as plt

def plot_single_predicted_vs_actual_log2(y_true, y_pred, feature_name="BRAM",
                                        save_path=None, category_ranges=None):
    """
    Single-feature log-log Predicted vs. Actual scatter, colored by layer type.
    The two Dense blocks share the same color.

    category_ranges: list of (label, start_idx, end_idx, color_key) with INCLUSIVE ends.
        Use end_idx = None for the final open-ended block.
    """
    y_true = np.array(y_true).flatten()
    y_pred = np.array(y_pred).flatten()
    n = len(y_pred)

    plt.figure(figsize=(5.5, 5))

    # color_key groups blocks that should share a color
    if category_ranges is None:
        category_ranges = [
            ("Dense",  0,     15160, "dense"),   # Dense 1
            ("Conv2D", 15161, 17025, "conv2d"),
            ("Conv1D", 17026, 19020, "conv1d"),
            ("Dense",  19021, None,  "dense"),   # Dense 2 -> same color, same label
        ]

    # one color per color_key (Dense1 & Dense2 both map to "dense")
    color_map = {
        "dense":  "#1f77b4",  # blue
        "conv2d": "#2ca02c",  # green
        "conv1d": "#ff7f0e",  # orange
    }

    drawn_labels = set()  # avoid duplicate "Dense" legend entries
    for label, start, end, key in category_ranges:
        stop = n if end is None else end + 1   # +1 -> inclusive end
        sl = slice(start, stop)
        # only attach a legend label the first time we see it
        legend_label = label if label not in drawn_labels else None
        drawn_labels.add(label)
        plt.scatter(y_true[sl], y_pred[sl],
                    color=color_map[key], alpha=0.5, edgecolors='none',
                    s=25, label=legend_label)

    # Perfect-fit line based on ALL points
    all_min = min(y_true.min(), y_pred.min())
    all_max = max(y_true.max(), y_pred.max())
    line_min = max(1e-3, all_min * 0.5)
    line_max = all_max * 2
    line_range = np.linspace(line_min, line_max, 100)
    plt.plot(line_range, line_range, color='red', linestyle='-',
             linewidth=1.5, label='Perfect Fit ($y=x$)')

    plt.xscale('log')
    plt.yscale('log')

    axis_min = max(1e-1, all_min * 0.8)
    axis_max = all_max * 1.5
    plt.xlim(axis_min, axis_max)
    plt.ylim(axis_min, axis_max)

    plt.xlabel(f'Actual {feature_name}', fontsize=14, labelpad=8)
    plt.ylabel(f'Predicted {feature_name}', fontsize=14, labelpad=8)
    plt.tick_params(axis='both', which='major', labelsize=14)

    plt.legend(loc='upper left', fontsize=10, frameon=True)
    plt.tight_layout()

    if save_path:
        plt.savefig(f"{save_path}/{feature_name}_scatter.pdf", dpi=300)
        print(f"Plot saved to {save_path}")

    plt.show()
def plot_single_predicted_vs_actual_log(y_true, y_pred, feature_name="BRAM", save_path=None):
    """
    Creates a single-feature log-log Predicted vs. Actual scatter plot.
    
    Parameters:
    - y_true: 1D numpy array or list of true values.
    - y_pred: 1D numpy array or list of predicted values.
    - feature_name: String for axis labels (e.g., 'BRAM')
    - save_path: Path to save the image file (optional)
    """
    # Ensure inputs are flat numpy arrays
    y_true = np.array(y_true).flatten()
    y_pred = np.array(y_pred).flatten()
    
    plt.figure(figsize=(5.5, 5))
    
    # Scatter plot of the data points
    # Alpha makes overlapping points transparent to show data density
    plt.scatter(y_true, y_pred, color='#1f77b4', alpha=0.5, edgecolors='none', s=25, label='Data Points')
    
    # Find overall min and max to draw the perfect diagonal line
    all_min = min(y_true.min(), y_pred.min())
    all_max = max(y_true.max(), y_pred.max())
    
    # Generate the perfect fit line (y = x)
    # Ensure we don't pass 0 or negative numbers into the log-scale line generator
    line_min = max(1e-3, all_min * 0.5)
    line_max = all_max * 2
    line_range = np.linspace(line_min, line_max, 100)
    plt.plot(line_range, line_range, color='red', linestyle='-', linewidth=1.5, label='Perfect Fit ($y=x$)')
    
    # Set log scales for both axes
    plt.xscale('log')
    plt.yscale('log')
    
    # Set identical axis limits to keep the plot perfectly square
    axis_min = max(1e-1, all_min * 0.8)
    axis_max = all_max * 1.5
    plt.xlim(axis_min, axis_max)
    plt.ylim(axis_min, axis_max)
    
    # Labels and structural formatting matching your reference
    plt.xlabel(f'Actual {feature_name}', fontsize=14, labelpad=8)
    plt.ylabel(f'Predicted {feature_name}', fontsize=14, labelpad=8)
    plt.tick_params(axis='both', which='major', labelsize=14)
    
    plt.legend(loc='upper left', fontsize=10, frameon=True)
    plt.tight_layout()
    
    if save_path:
        # Changed format string extension to .pdf and removed dpi (PDF handles resolution scale natively)
        plt.savefig(f"{save_path}/{feature_name}_scatter.pdf", bbox_inches='tight')
        print(f"Plot saved as vector PDF to {save_path}")
        
    plt.show()

# ==========================================
# EXAMPLE IMPLEMENTATION WITH DUMMY DATA
# ==========================================

# ==========================================
# EXAMPLE USAGE (Testing with dummy data)
# ==========================================


# ==========================================
# EXAMPLE USAGE (Testing with dummy data)
# ==========================================

# Example Usage:
# y_true_exemplar = np.array([100, 500, 2000, 5000])
# y_pred_exemplar = np.array([80, 550, 1500, 4800])
# plot_rpe(y_true_exemplar, y_pred_exemplar, target_name="LUTs")
import numpy as np
import matplotlib.pyplot as plt

import numpy as np
import matplotlib.pyplot as plt

import numpy as np
import matplotlib.pyplot as plt

def plot_single_predicted_vs_actual_log1(y_true, y_pred, feature_name="BRAM",
                                        save_path=None, category_ranges=None):
    """
    Single-feature log-log Predicted vs. Actual scatter, colored by category.
    """
    y_true = np.array(y_true).flatten()
    y_pred = np.array(y_pred).flatten()

    fig, ax = plt.subplots(figsize=(7, 5))   # wider to leave room for legend

    if category_ranges is None:
        category_ranges = [
            ("Jet",      0,   123),
            ("Quarks",   124, 249),
            ("Anomaly",  250, 382),
            ("Particle", 383, 509),
            ("Bipc",     510, 628),
            ("Automlp",  629, 755),
            ("Cookie",   756, 885),
        ]

    cmap = plt.get_cmap("tab10")
    colors = [cmap(k % 10) for k in range(len(category_ranges))]

    for k, (label, start, end) in enumerate(category_ranges):
        sl = slice(start, end + 1)
        ax.scatter(y_true[sl], y_pred[sl],
                   color=colors[k], alpha=0.5, edgecolors='none',
                   s=25, label=label)

    all_min = min(y_true.min(), y_pred.min())
    all_max = max(y_true.max(), y_pred.max())
    line_min = max(1e-3, all_min * 0.5)
    line_max = all_max * 2
    line_range = np.linspace(line_min, line_max, 100)
    ax.plot(line_range, line_range, color='red', linestyle='-',
            linewidth=1.5, label='Perfect Fit ($y=x$)')

    ax.set_xscale('log')
    ax.set_yscale('log')

    axis_min = max(1e-1, all_min * 0.8)
    axis_max = all_max * 1.5
    ax.set_xlim(axis_min, axis_max)
    ax.set_ylim(axis_min, axis_max)

    ax.set_xlabel(f'Actual {feature_name}', fontsize=14, labelpad=8)
    ax.set_ylabel(f'Predicted {feature_name}', fontsize=14, labelpad=8)
    ax.tick_params(axis='both', which='major', labelsize=14)

    # Legend outside, to the right
    ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5),
              fontsize=9, frameon=True)

    # Reserve right-side space INSTEAD of tight_layout()
    fig.subplots_adjust(right=0.72)

    if save_path:
        fig.savefig(f"{save_path}/{feature_name}_scatter.pdf",
                    dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")

    plt.show()