import numpy as np
import torch
import time
import sys, os
sys.path.append(os.path.dirname(os.path.abspath('C:/Users/LENOVO/Desktop/wa-hls4ml-main/data')))
import math
sys.path.append(os.path.dirname(os.path.abspath('C:/Users/LENOVO/Desktop/wa-hls4ml-main/plots')))

import copy
import wa_hls4ml_model_copy
import data.wa_hls4ml_data_plot as wa_hls4ml_data_plot
from data.data_preprocessing2 import preprocess_data
from model.wa_hls4ml_model_copy import save_model

from data.wa_hls4ml_data_processing_conv1d_2 import preprocess_data as preprocess1
from data.wa_hls4ml_data_processing_conv2d import preprocess_data as preprocess2
from data.wa_hls4ml_data_processing_conv1d_2_transformer import preprocess_data as preprocess3
from data.wa_hls4ml_data_processing_conv2d_transformer import preprocess_data as preprocess4

from torch_geometric import loader as gloader
from plots.Plot_Conv import plot_rpe_boxplot,generate_single_hls_boxplot,plot_single_predicted_vs_actual_log1,plot_single_predicted_vs_actual_log,plot_single_predicted_vs_actual_log2

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, confusion_matrix

from model.wa_hls4ml_model_copy import load_model
from data.wa_hls4ml_plotly import plot_results
from data.wa_hls4ml_data_plot import plot_histograms, plot_box_plots

def smape_exact(y_true, y_pred):
    """
    Calculate SMAPE exactly as defined in the image:
    SMAPE = (200 / n) * sum( |yi - ŷi| / (|yi| + |ŷi| + 1) )
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # Numerator: |yi - ŷi|
    numerator = np.abs(y_true - y_pred)
    
    # Denominator: |yi| + |ŷi| + 1
    denominator = np.abs(y_true) + np.abs(y_pred) + 1
    
    # Calculate sum and apply the (200 / n) multiplier
    # np.mean calculates sum(x)/n automatically
    return 200 * np.mean(numerator / denominator)

def calculate_metrics(y_test, y_pred):
    ''' Calculate out MAE, MSE, RMSE, and R^2 '''
    #y_test=y_test.numpy()
    
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    smape1 = smape_exact(y_test,y_pred)

    print(f'Symmetric mean absolute percentage error (SMAPE): {smape1}')
    #print(f'Mean Absolute Error (MAE): {mae}')
    #print(f'Mean Squared Error (MSE): {mse}')
    print(f'Root Mean Squared Error (RMSE): {rmse}')
    print(f'R-squared (R2 Score): {r2}')


def display_results_classifier(X_test, X_raw_test, y_test, output_features, folder_name, is_graph=False):
    ''' Display the results of the classification model '''

    model = load_model(folder_name+'/classification').to("cpu")
    model.switch_device("cpu")
    model.eval()

    with torch.no_grad():

        # Predict the output for X_test
        if is_graph:
            X_loader = gloader.DataLoader(X_test, batch_size=len(X_test))
            X = next(iter(X_loader))
            y_pred = model(X).detach().numpy()
        else:
            y_pred = model(torch.tensor(X_test)).detach().numpy()

    # Calculate metrics
    calculate_metrics(y_test, y_pred)

    # Calculate confusion matrix
    y_pred_binary = np.where(y_pred > 0.5, 1, 0)
    confusion = confusion_matrix(y_pred_binary, y_test)
    print('Confusion matrix:')
    print(confusion)

    # plot our classification results
    y_test_2d = np.reshape(y_test, (y_test.shape[0], 1))
    plot_results("classifier", False, y_test_2d, y_pred, X_raw_test, output_features, folder_name)

def display_results_regressor(X_test, X_raw_test, y_test, output_features, folder_name, is_graph):
    ''' Display the results of the regression models '''

    y_pred = np.empty(y_test.shape)
    

    #mean = np.load("C:/Users/LENOVO/Desktop/wa-hls4ml-main/conv2d/meantarget.npy")
    #std  = np.load("C:/Users/LENOVO/Desktop/wa-hls4ml-main/conv2d/stdevtarget.npy")
    #print(mean)
    #mean = mean.to('cpu')
    #std = std.to('cpu')

    i = 0
    for feature in output_features:
        
        model = load_model(folder_name+'/regression_'+feature).to("cpu")
        model.switch_device("cpu")
        model.eval()

        with torch.no_grad():
            # Predict the output of this specific feature for X_test
            if is_graph:
                X_loader = gloader.DataLoader(X_test, batch_size=len(X_test))
                X = next(iter(X_loader))
                X.to("cpu")
                y_pred_norm = model(X).detach().numpy()             
            else:
                y_pred_norm = model(torch.tensor(X_test)).detach().numpy()
            y_pred_norm = y_pred_norm[:, 0]
            y_pred_norm=torch.tensor(y_pred_norm)
            # ---- INVERSE NORMALIZATION ----
            #y_pred_log = y_pred_norm * std[i] + mean[i]
            #y_pred_log=torch.tensor(y_pred_log)
            # ---- INVERSE LOG SCALING ----
            
            y_pred_real = torch.exp(y_pred_norm)-1e-8
            
            print("Part " + feature + ": " + str(y_pred_norm.shape))
            print(torch.sqrt(torch.nn.functional.mse_loss(torch.tensor(y_pred_real), torch.tensor(y_test[:, i]))))
            calculate_metrics(y_test[:,i], np.array(y_pred_real))


        # Consolidate feature predictions
        y_pred[:, i] = y_pred_real
        
        i+=1
       

    # Calculate metrics
    calculate_metrics(y_test, y_pred)

    # plot our regression results
    #plot_results("regression_all", False, y_test, y_pred, X_raw_test, output_features, folder_name)



    #plot_box_plots(y_pred=y_pred, y_test=y_test, folder_name=folder_name)


def test_regression_classification_union(X_test, X_raw_test, y_test, features_without_classification, feature_classification_task, folder_name, is_graph = False):
    '''Test the effectiveness of the whole model, first doing classification, and using that result to help with regression'''

    features_with_classification = features_without_classification + feature_classification_task

    model_classifier = load_model(folder_name+"/classification").to("cuda")
    model_classifier.switch_device("cpu")

    # predict the classes of the test dataset, then convert to binary 1/0
    if is_graph:
        X_loader = gloader.DataLoader(X_test, batch_size=len(X_test))
        X = next(iter(X_loader))
        class_pred = model_classifier(X).detach().numpy()
    else:
        class_pred = model_classifier(torch.tensor(X_test)).detach().numpy()
    class_binary = np.where(class_pred > 0.5, 1, 0)
    print("Binary classification created, shape:")
    print(class_binary.shape)

    # get only the predicted successes for regression prediction
    succeeded_idx = np.nonzero(class_binary)[0]
    print("Indices of success created, shape:")
    print(succeeded_idx.shape)

    if is_graph:
        X_test_only_success = []
        for i in succeeded_idx:
            X_test_only_success.append(X_test[i])
        y_regression_pred = np.empty((len(X_test_only_success), 6))
    else:
        X_test_only_success = X_test[succeeded_idx]
        y_regression_pred = np.empty((X_test_only_success.shape[0], 6))

    i = 0
    for feature in features_without_classification:
        model_regressor = load_model(folder_name+'/regression_'+feature+'/').to("cpu")
        model_regressor.switch_device("cpu")

        if is_graph:
            X_loader = gloader.DataLoader(X_test_only_success, batch_size=len(X_test_only_success))
            X = next(iter(X_loader))
            y_regression_pred_slice = model_regressor(X).detach().numpy()
        else:
            y_regression_pred_slice = model_regressor(torch.tensor(X_test_only_success)).detach().cpu().numpy()
        y_regression_pred[:, i] = y_regression_pred_slice[:, 0]
        i += 1

    # Add back the classification as a prediction index (does not yet need to have the data)
    y_regression_pred_with_classification_column = np.append(y_regression_pred, np.full((y_regression_pred.shape[0], 1), 1), axis=1)

    # Restore the indices that fail classification
    y_regression_pred_reshaped = np.empty((class_binary.shape[0], y_regression_pred_with_classification_column.shape[1]))
    y_regression_pred_reshaped[succeeded_idx] = y_regression_pred_with_classification_column

    y_pred = np.where(class_binary > 0, y_regression_pred_reshaped, -1)

    # set the classification predictions as the 0/1 binary for error calc
    y_pred[:, -1] = class_binary[:, 0]

    print("Added the classification predictions to the output, shape:")
    print(y_pred.shape)

    # Calculate metrics
    calculate_metrics(y_test, y_pred)

    # Generate histograms for all
    plot_histograms(y_pred, y_test, features_with_classification, folder_name)

    # now set classification predictions to be the classification model's raw outputs
    y_pred[:, 6] = class_pred[:,0]

    # use plotly to create result graph
    plot_results("both", False, y_test, y_pred, X_raw_test, features_with_classification, folder_name)
def display_results_regressor2(X_test, X_raw_test, y_test, output_features, folder_name, is_graph):
    ''' Display the results of the regression models '''

    y_pred = np.empty(y_test.shape)
    

    #mean = np.load("C:/Users/LENOVO/Desktop/wa-hls4ml-main/dense-2/meantarget.npy")
    #std  = np.load("C:/Users/LENOVO/Desktop/wa-hls4ml-main/dense-2/stdevtarget.npy")
    #print(mean)
    #mean = mean.to('cpu')
    #std = std.to('cpu')

    i = 0
    model = load_model(folder_name+'/all').to("cpu")
    model.switch_device("cpu")
    model.eval()
    
    for feature in output_features:
        
        with torch.no_grad():
            # Predict the output of this specific feature for X_test
            if is_graph:
                X_loader = gloader.DataLoader(X_test, batch_size=len(X_test))
                print(len(X_test),'shape o')
            
                X = next(iter(X_loader))
                X.to("cpu")
                print(len(X),'shape o')
                y_pred_norm = model(X).detach().numpy()             
            else:
                y_pred_norm = model(torch.tensor(X_test)).detach().numpy()

        
            y_pred_norm = y_pred_norm[:, i]
            y_pred_norm=torch.tensor(y_pred_norm)
            # ---- INVERSE NORMALIZATION ----
            #y_pred_log = y_pred_norm * std[i] + mean[i]
            #y_pred_log=torch.tensor(y_pred_log)
            # ---- INVERSE LOG SCALING ----
            
            y_pred_real = torch.exp(y_pred_norm)-1e-8
            ft=feature
            if feature=="WorstLatency_hls":
             ft="Latency"
            elif feature=="IntervalMax_hls":
             ft="II"
            elif feature=="DSP_hls":
             ft="DSP"
            print("Part " + feature + ": " + str(y_pred_norm.shape))
            print(torch.sqrt(torch.nn.functional.mse_loss(torch.tensor(y_pred_real), torch.tensor(y_test[:, i]))))
            calculate_metrics(y_test[:,i],np.array(y_pred_real))
            #plot_rpe_boxplot(y_pred=y_pred_real,y_true=y_test[:,i],save_path='C:/Users/LENOVO/Desktop/wa-hls4ml-main/all-1',feature_name=ft)
            #plot_single_predicted_vs_actual_log(y_pred=y_pred_real,y_true=y_test[:,i],save_path='C:/Users/LENOVO/Desktop/wa-hls4ml-main/all-1',feature_name=ft)


        # Consolidate feature predictions
        y_pred[:, i] = y_pred_real
        
        i+=1
import numpy as np
import torch

def display_results_regressor4(
    X_test, X_raw_test, y_test, output_features, folder_name, is_graph, batch_size=4096
):
    # 1. Load model once (NOT timed — loading isn't inference)
    model = load_model(folder_name + "/all").to("cpu")
    model.switch_device("cpu")
    model.eval()

    torch.set_num_threads(torch.get_num_threads())

    n_samples = y_test.shape[0]
    n_features = len(output_features)
    y_pred_all_real = torch.empty((n_samples, n_features), dtype=torch.float32)

    # ---- inference timing starts here ----
    inference_start = time.perf_counter()

    with torch.inference_mode():
        if is_graph:
            X_loader = gloader.DataLoader(
                X_test, batch_size=batch_size, shuffle=False
            )
            start = 0
            for batch in X_loader:
                batch = batch.to("cpu")
                out = model(batch)
                bsz = out.shape[0]
                y_pred_all_real[start : start + bsz] = torch.exp(out) - 1e-8
                start += bsz
        else:
            X_tensor = torch.from_numpy(np.asarray(X_test, dtype=np.float32))
            for start in range(0, n_samples, batch_size):
                end = min(start + batch_size, n_samples)
                out = model(X_tensor[start:end])
                y_pred_all_real[start:end] = torch.exp(out) - 1e-8

    inference_end = time.perf_counter()
    # ---- inference timing ends here ----

    total_inference_s = inference_end - inference_start
    per_sample_ms = (total_inference_s / n_samples) * 1000.0
    throughput = n_samples / total_inference_s

    print(f"\n--- Inference Timing ---")
    print(f"Total inference time : {total_inference_s:.4f} s for {n_samples} samples")
    print(f"Per-sample latency   : {per_sample_ms:.4f} ms")
    print(f"Throughput           : {throughput:.1f} samples/s")


    y_pred_all_real_np = y_pred_all_real.numpy()
    y_test_np = np.asarray(y_test)

    # Dictionary mapping internal dataset tags to exact acronym glossary variants
    feature_name_map = {
        "WorstLatency_hls": "Cycles",
        "IntervalMax_hls": "II",
        "DSP_hls": "DSP",
        "BRAM_18K_hls": "BRAM",
        "FF_hls": "FF",
        "LUT_hls": "LUT",
    }

    # Initialize storage container structured for the plotting pipeline
    compiled_results = {}

    # 3. Process individual features
    for i, feature in enumerate(output_features):
        ft_lbl = feature_name_map.get(feature, feature)

        y_pred_real_col = y_pred_all_real_np[:, i]
        y_true_col = y_test_np[:, i]

        print(f"\nEvaluating Target Attribute: {feature} ({ft_lbl})")
        calculate_metrics(y_true_col, y_pred_real_col)

        compiled_results[ft_lbl] = (y_true_col, y_pred_real_col)

    # 4. Return predictions for downstream use
    return compiled_results, y_pred_all_real_np, y_test_np

    
def display_results_regressor3(X_test, X_raw_test, y_test, output_features, folder_name, is_graph):
    ''' Display the results of the regression models '''

    y_pred = np.empty(y_test.shape)
    
    # 1. Load and prepare model once
    model = load_model(folder_name + '/all').to("cpu")
    model.switch_device("cpu")
    model.eval()
    
    # 2. Run model evaluation exactly ONCE
    with torch.no_grad():
        if is_graph:
            X_loader = gloader.DataLoader(X_test, batch_size=len(X_test))
            print(len(X_test), 'shape o')
            
            X = next(iter(X_loader))
            X.to("cpu")
            print(len(X), 'shape o')
            
            # Global inference pass for GNN
            y_pred_all_norm = model(X)
        else:
            # Global inference pass for MLP / Transformer
            y_pred_all_norm = model(torch.tensor(X_test, dtype=torch.float32))
            
        # Convert entire prediction matrix to PyTorch tensor for inverse scaling
        if not isinstance(y_pred_all_norm, torch.Tensor):
            y_pred_all_norm = torch.tensor(y_pred_all_norm)

        # ---- INVERSE LOG SCALING (Vectorized for all features at once) ----
        y_pred_all_real = torch.exp(y_pred_all_norm) - 1e-8
        #plot_rpe_boxplot(y_pred=y_pred_real, y_true=y_true_feature, 
                         #save_path='C:/Users/LENOVO/Desktop/wa-hls4ml-main/all-1', feature_name=ft)
                         
        #plot_single_predicted_vs_actual_log1(y_pred=y_pred_real, y_true=y_true_feature, 
                                            #save_path='C:/Users/LENOVO/Desktop/wa-hls4ml-main/all-1', feature_name=ft)

    # 3. Loop through features only to slice, evaluate, and plot results
    for i, feature in enumerate(output_features):
        
        # Extract the column for the current target feature
        y_pred_real = y_pred_all_real[:, i]
        y_true_feature = torch.tensor(y_test[:, i])
        
        # Standardize feature naming clean-up
        ft = feature
        if feature == "WorstLatency_hls":
            ft = "Latency"
        elif feature == "IntervalMax_hls":
            ft = "II"
        elif feature == "DSP_hls":
            ft = "DSP"
            
        print(f"Part {feature}: {y_pred_real.shape}")
        
        # Calculate overall RMSE
        rmse_val = torch.sqrt(torch.nn.functional.mse_loss(y_pred_real, y_true_feature))
        print(rmse_val)
        
        # Metrics and plotting functions expect numpy arrays / tensors
        calculate_metrics(y_test[:, i], y_pred_real.numpy())
        
        plot_rpe_boxplot(y_pred=y_pred_real, y_true=y_true_feature, 
                         save_path='C:/Users/LENOVO/Desktop/wa-hls4ml-main/all-1', feature_name=ft)
                         
        plot_single_predicted_vs_actual_log1(y_pred=y_pred_real, y_true=y_true_feature, 
                                            save_path='C:/Users/LENOVO/Desktop/wa-hls4ml-main/all-1', feature_name=ft)

        # Consolidate feature predictions into the final return tracking array
        y_pred[:, i] = y_pred_real.numpy()
        
    return y_pred
import numpy as np
import matplotlib.pyplot as plt


import numpy as np
import matplotlib.pyplot as plt


def plot_combined_scatter(
    comp_1d, comp_2d, feature_name="DSP", save_path=None,
    label_1d="1D CNN", label_2d="2D CNN",
    color_1d="#F59E0B", color_2d="#0D9488",
):
    """
    Creates a single-feature log-log Predicted vs. Actual scatter plot,
    overlaying 1D and 2D CNN results, colour-coded by type.

    Parameters:
    - comp_1d, comp_2d: dicts from display_results_regressor4, each mapping a
      feature label (e.g. 'DSP') to (y_true, y_pred).
    - feature_name: String for axis labels and the target to plot (e.g. 'DSP').
    - save_path: Directory to save the PDF (optional).
    """
    # Pull the (true, pred) pairs for the chosen target from both result dicts
    y_true_1d, y_pred_1d = comp_1d[feature_name]
    y_true_2d, y_pred_2d = comp_2d[feature_name]

    # Ensure inputs are flat numpy arrays
    y_true_1d = np.array(y_true_1d).flatten()
    y_pred_1d = np.array(y_pred_1d).flatten()
    y_true_2d = np.array(y_true_2d).flatten()
    y_pred_2d = np.array(y_pred_2d).flatten()

    plt.figure(figsize=(5.5, 5))

    # Scatter plots, colour-coded by type (alpha for density)
    plt.scatter(y_true_1d, y_pred_1d, color=color_1d, alpha=0.5,
                edgecolors='none', s=25, label=label_1d)
    plt.scatter(y_true_2d, y_pred_2d, color=color_2d, alpha=0.5,
                edgecolors='none', s=25, label=label_2d)

    # Find overall min and max across BOTH datasets to draw the diagonal
    all_true = np.concatenate([y_true_1d, y_true_2d])
    all_pred = np.concatenate([y_pred_1d, y_pred_2d])
    all_min = min(all_true.min(), all_pred.min())
    all_max = max(all_true.max(), all_pred.max())

    # Generate the perfect fit line (y = x)
    line_min = max(1e-3, all_min * 0.5)
    line_max = all_max * 2
    line_range = np.linspace(line_min, line_max, 100)
    plt.plot(line_range, line_range, color='red', linestyle='-',
             linewidth=1.5, label='Perfect Fit ($y=x$)')

    # Set log scales for both axes
    plt.xscale('log')
    plt.yscale('log')
    plt.grid(True, which='major', linestyle='-', linewidth=0.6, color='#cccccc')
    #plt.grid(True, which='minor', linestyle='-', linewidth=0.4, color='#e8e8e8') 
    # Set identical axis limits to keep the plot perfectly square
    axis_min = max(1e-1, all_min * 0.8)
    axis_max = all_max * 1.5
    plt.xlim(axis_min, axis_max)
    plt.ylim(axis_min, axis_max)

    # Labels and structural formatting matching the reference
    plt.xlabel(f'Actual {feature_name}', fontsize=14, labelpad=8)
    plt.ylabel(f'Predicted {feature_name}', fontsize=14, labelpad=8)
    plt.tick_params(axis='both', which='major', labelsize=14)

    plt.legend(loc='upper left', fontsize=10, frameon=True)
    plt.tight_layout()

    if save_path:
        plt.savefig(f"{save_path}", bbox_inches='tight')
        print(f"Plot saved as vector PDF to {save_path}")

    plt.show()
mean1 = np.load('C:/Users/LENOVO/Desktop/wa-hls4ml-main/conv1d-all' + "/mean.npy")    
stdev1 = np.load('C:/Users/LENOVO/Desktop/wa-hls4ml-main/conv1d-all' + "/stdev.npy")
X_train,X_test,y_train,y_test,X_raw_train,X_raw_test=preprocess1(model_folder='C:/Users/LENOVO/Desktop/wa-hls4ml-main/conv1d-all',is_graph=True,input_folder='auto_parsed_json_conv1dtest_layers_config.csv',input_folder1='auto_parsed_json_conv1dtest_models.csv',doing_train_test_split=False,dev='cuda',mean=mean1,stdev=stdev1)
print('y_test',y_test[0])
comp1,y_pred1,y_test1=display_results_regressor4(X_test,X_raw_test,y_test, ["WorstLatency_hls",'IntervalMax_hls',"FF_hls", "LUT_hls", "BRAM_18K_hls", "DSP_hls"],'C:/Users/LENOVO/Desktop/wa-hls4ml-main/conv1d-all',True)
mean1 = np.load('C:/Users/LENOVO/Desktop/wa-hls4ml-main/conv2d-all' + "/mean.npy")
stdev1 = np.load('C:/Users/LENOVO/Desktop/wa-hls4ml-main/conv2d-all' + "/stdev.npy")
X_train,X_test,y_train,y_test,X_raw_train,X_raw_test=preprocess2(model_folder='C:/Users/LENOVO/Desktop/wa-hls4ml-main/conv2d-all',is_graph=True,input_folder='auto_parsed_json_conv2dtest_layers_config.csv',input_folder1='auto_parsed_json_conv2dtest_models.csv',doing_train_test_split=False,dev='cuda',mean=mean1,stdev=stdev1)
print('y_test',y_test[0])
comp2,y_pred2,y_test2=display_results_regressor4(X_test,X_raw_test,y_test, ["WorstLatency_hls",'IntervalMax_hls',"FF_hls", "LUT_hls", "BRAM_18K_hls", "DSP_hls"],'C:/Users/LENOVO/Desktop/wa-hls4ml-main/conv2d-all',True)
plot_combined_scatter(
    comp1, comp2,
    feature_name="DSP",
    save_path="C:/Users/LENOVO/Desktop/wa-hls4ml-main/clustered/cnnDSP.pdf",
)
plot_combined_scatter(
    comp1, comp2,
    feature_name="II",
    save_path="C:/Users/LENOVO/Desktop/wa-hls4ml-main/clustered/cnnII.pdf",
)
plot_combined_scatter(
    comp1, comp2,
    feature_name="Cycles",
    save_path="C:/Users/LENOVO/Desktop/wa-hls4ml-main/clustered/cnnLatency.pdf",
)