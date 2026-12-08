import matplotlib.pyplot as plt
import numpy as np
import math
import os, sys


def plot_results(name, mpl_plots, y_test, y_pred, X_raw_test, output_features, folder_name):

    colors = ['blue', 'green', 'red', 'cyan', 'magenta', 'yellow', 'orange']

    if mpl_plots:
        # Iterate over each column
        print(y_test[0])
        print(y_test[1])
        for i in range(y_test.shape[1]):
            plt.figure(figsize=(10, 6))  # Create a new figure for each plot
            print(output_features[i])
            plt.scatter(y_test[:, i], y_pred[:, i], s=20, label=output_features[i])
            plt.title('Actual vs Predicted for ' + output_features[i])
            plt.xlabel('Actual Value')
            plt.ylabel('Predicted Value')
            plt.legend()

            # Plot a diagonal (for reference)
            plt.plot([np.min(y_test[:, i]), np.max(y_test[:, i])], [np.min(y_test[:, i]), np.max(y_test[:, i])], 'r')
            plt.tight_layout()
            plt.savefig(folder_name+"/plots/" + output_features[i] + '_predicted_vs_true.png')
            plt.show()


    import plotly.graph_objects as go
    import plotly.io as pio

    # Create a figure
    fig = go.Figure()

    marker_shapes = {0: 'star', 1: 'square'}
    strat_dict = {0: 'Latency', 1: 'Resource'}

    # Calculate the overall min and max values for the reference line
    overall_min = np.min(y_test)
    overall_max = np.max(y_test)
    n_features = len(output_features)
    n_cols = 2
    n_rows = math.ceil(n_features / n_cols)

    # Create a subplot
    import plotly.subplots as sp
    fig = sp.make_subplots(rows=n_rows, cols=n_cols,
                           vertical_spacing=0.03, horizontal_spacing=0.03,
                            x_title='Actual Value',
                            y_title='Predicted Value',
                           subplot_titles=output_features)

    # Iterate over each column
    for i in range(n_features):

     row = i // n_cols + 1
     col = i % n_cols + 1

     mask = np.ones(len(X_raw_test), dtype=bool)

     scatter = go.Scatter(
        x=y_test[mask, i],
        y=y_pred[mask, i],
        mode='markers',
        name=output_features[i],
        marker=dict(
            symbol='circle',
            color=colors[i],
            size=10,
            opacity=0.7,
        ),
        hovertemplate=
        '<i>Actual</i>: %{x}<br>' +
        '<b>Predicted</b>: %{y}<br><extra></extra>',
    )

     fig.add_trace(scatter, row=row, col=col)


    # Set the layout
    fig.update_layout(height=1900, width=1900, title='wa-hls4ml 1-Layer Dense Toy Model - Actual vs Predicted')

    directory = folder_name+'/plots/scatterplots/'

    if not os.path.exists(directory):
        os.makedirs(directory)

    pio.write_html(fig, file=directory+name+'_wa-hls4ml_outputs.html', auto_open=False)
    # py.plot(fig, filename='wa-hls4ml_outputs', auto_open=False)
    # Show the plot
    # fig.show()
