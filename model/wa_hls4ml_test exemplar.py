import numpy as np
import torch

import sys, os
sys.path.append(os.path.dirname(os.path.abspath('C:/Users/LENOVO/Desktop/wa-hls4ml-main/data')))
import math
import copy
from plots.Plot_Conv import plot_rpe_boxplot,plot_single_predicted_vs_actual_log1,generate_single_hls_boxplot

import wa_hls4ml_model_copy
import data.wa_hls4ml_data_plot as wa_hls4ml_data_plot
from data.wa_hls4ml_data_processing_dense import preprocess_data
from model.wa_hls4ml_model_copy import save_model
sys.path.append(os.path.dirname(os.path.abspath('C:/Users/LENOVO/Desktop/wa-hls4ml-main/plots')))


from torch_geometric import loader as gloader

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, confusion_matrix

from model.wa_hls4ml_model_copy import load_model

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
    

    mean = np.load("C:/Users/LENOVO/Desktop/wa-hls4ml-main/dense-2/meantarget.npy")
    std  = np.load("C:/Users/LENOVO/Desktop/wa-hls4ml-main/dense-2/stdevtarget.npy")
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
                print(len(X_test),'shape -1')
                X = next(iter(X_loader))
                X.to("cpu")
                print(len(X),'shape o')
                y_pred_norm = model(X).detach().numpy() 
                print(y_pred_norm.shape,'shape 0')            
            else:
                y_pred_norm = model(torch.tensor(X_test)).detach().numpy()
            y_pred_norm = y_pred_norm[:, 0]
            y_pred_norm=torch.tensor(y_pred_norm)
            print(y_pred_norm.shape, 'shape 1')
            # ---- INVERSE NORMALIZATION ----
            y_pred_log = y_pred_norm * std[i] + mean[i]
            y_pred_log=torch.tensor(y_pred_log)
            # ---- INVERSE LOG SCALING ----
            
            y_pred_real = torch.exp(y_pred_norm)-1e-8
            #print('shapes',y_pred_real.shape, y_test[:,i].shape)
            print("Part " + feature + ": " + str(y_pred_norm.shape))
            print(torch.sqrt(torch.nn.functional.mse_loss(torch.tensor(y_pred_real), torch.tensor(y_test[:, i]))))
            calculate_metrics(y_test[:,i],np.array(y_pred_real))


        # Consolidate feature predictions
        y_pred[:, i] = y_pred_real
        
        i+=1
       

    # Calculate metrics
    calculate_metrics(y_test, y_pred)

    # plot our regression results
    #plot_results("regression_all", False, y_test, y_pred, X_raw_test, output_features, folder_name)



    #plot_box_plots(y_pred=y_pred, y_test=y_test, folder_name=folder_name)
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
            
            print("Part " + feature + ": " + str(y_pred_norm.shape))
            print(torch.sqrt(torch.nn.functional.mse_loss(torch.tensor(y_pred_real), torch.tensor(y_test[:, i]))))
            calculate_metrics(y_test[:,i],np.array(y_pred_real))


        # Consolidate feature predictions
        y_pred[:, i] = y_pred_real
        
        i+=1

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
def display_results_regressor4(
    X_test, X_raw_test, y_test, output_features, folder_name, is_graph, batch_size=4096
):
    """Display the results of the regression models and compile structured outputs

    for relative error visualization workflows.
    """
    # 1. Load model once
    model = load_model(folder_name + "/all").to("cpu")
    model.switch_device("cpu")
    model.eval()

    # Use more CPU threads if available
    torch.set_num_threads(torch.get_num_threads())

    n_samples = y_test.shape[0]
    n_features = len(output_features)
    y_pred_all_real = torch.empty((n_samples, n_features), dtype=torch.float32)

    # 2. Run inference in BATCHES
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
                y_pred_all_real[start : start + bsz] = (
                    torch.exp(out) - 1e-8
                )  # Revert log transform safely
                start += bsz
        else:
            X_tensor = torch.from_numpy(
                np.asarray(X_test, dtype=np.float32)
            )
            for start in range(0, n_samples, batch_size):
                end = min(start + batch_size, n_samples)
                out = model(X_tensor[start:end])
                y_pred_all_real[start:end] = torch.exp(out) - 1e-8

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
        # Map feature keys seamlessly to match your custom abbreviations.tex glossary labels
        ft_lbl = feature_name_map.get(feature, feature)

        y_pred_real_col = y_pred_all_real_np[:, i]
        y_true_col = y_test_np[:, i]

        print(f"\nEvaluating Target Attribute: {feature} ({ft_lbl})")
        calculate_metrics(y_true_col, y_pred_real_col)

        # Populate structured output mapping for this model execution layer
        compiled_results[ft_lbl] = (y_true_col, y_pred_real_col)
        #plot_single_predicted_vs_actual_log1(y_pred=y_pred_real_col,y_true=y_test[:,i],save_path='C:/Users/LENOVO/Desktop/wa-hls4ml-main/dense-all',feature_name=ft_lbl)

    #generate_single_hls_boxplot(
    #model_results=compiled_results,
    #model_name="Proposed GNN",
    #save_path="C:/Users/LENOVO/Desktop/wa-hls4ml-main/dense-all/GNN-Box.pdf",
#)
mean1 = np.load('C:/Users/LENOVO/Desktop/wa-hls4ml-main/dense-all' + "/mean.npy")
stdev1 = np.load('C:/Users/LENOVO/Desktop/wa-hls4ml-main/dense-all' + "/stdev.npy")
# ---- Jet ----
X_train,X_test,y_train,y_test,X_raw_train,X_raw_test=preprocess_data(model_folder='C:/Users/LENOVO/Desktop/wa-hls4ml-main/dense-all',is_graph=True,input_folder='auto_parsed_json_jet_layers_config.csv',input_folder1='auto_parsed_json_jet_models.csv',doing_train_test_split=False,mean=mean1,stdev=stdev1)
print('Jet')
display_results_regressor4(X_test,X_raw_test,y_test, ["WorstLatency_hls",'IntervalMax_hls',"FF_hls", "LUT_hls", "BRAM_18K_hls", "DSP_hls"],'C:/Users/LENOVO/Desktop/wa-hls4ml-main/dense-all',True)

# ---- Quarks ----
X_train,X_test,y_train,y_test,X_raw_train,X_raw_test=preprocess_data(model_folder='C:/Users/LENOVO/Desktop/wa-hls4ml-main/dense-all',is_graph=True,input_folder='auto_parsed_json_quarks_layers_config.csv',input_folder1='auto_parsed_json_quarks_models.csv',doing_train_test_split=False,mean=mean1,stdev=stdev1)
print('Quarks')
display_results_regressor4(X_test,X_raw_test,y_test, ["WorstLatency_hls",'IntervalMax_hls',"FF_hls", "LUT_hls", "BRAM_18K_hls", "DSP_hls"],'C:/Users/LENOVO/Desktop/wa-hls4ml-main/dense-all',True)

# ---- Anomaly ----
X_train,X_test,y_train,y_test,X_raw_train,X_raw_test=preprocess_data(model_folder='C:/Users/LENOVO/Desktop/wa-hls4ml-main/dense-all',is_graph=True,input_folder='auto_parsed_json_anomaly_layers_config.csv',input_folder1='auto_parsed_json_anomaly_models.csv',doing_train_test_split=False,mean=mean1,stdev=stdev1)
print('Anomaly')
display_results_regressor4(X_test,X_raw_test,y_test, ["WorstLatency_hls",'IntervalMax_hls',"FF_hls", "LUT_hls", "BRAM_18K_hls", "DSP_hls"],'C:/Users/LENOVO/Desktop/wa-hls4ml-main/dense-all',True)

# ---- Particle ----
X_train,X_test,y_train,y_test,X_raw_train,X_raw_test=preprocess_data(model_folder='C:/Users/LENOVO/Desktop/wa-hls4ml-main/dense-all',is_graph=True,input_folder='auto_parsed_json_particle_layers_config.csv',input_folder1='auto_parsed_json_particle_models.csv',doing_train_test_split=False,mean=mean1,stdev=stdev1)
print('Particle')
display_results_regressor4(X_test,X_raw_test,y_test, ["WorstLatency_hls",'IntervalMax_hls',"FF_hls", "LUT_hls", "BRAM_18K_hls", "DSP_hls"],'C:/Users/LENOVO/Desktop/wa-hls4ml-main/dense-all',True)

# ---- Bipc ----
X_train,X_test,y_train,y_test,X_raw_train,X_raw_test=preprocess_data(model_folder='C:/Users/LENOVO/Desktop/wa-hls4ml-main/dense-all',is_graph=True,input_folder='auto_parsed_json_bipc_layers_config.csv',input_folder1='auto_parsed_json_bipc_models.csv',doing_train_test_split=False,mean=mean1,stdev=stdev1)
print('Bipc')
display_results_regressor4(X_test,X_raw_test,y_test, ["WorstLatency_hls",'IntervalMax_hls',"FF_hls", "LUT_hls", "BRAM_18K_hls", "DSP_hls"],'C:/Users/LENOVO/Desktop/wa-hls4ml-main/dense-all',True)

# ---- Automlp ----
X_train,X_test,y_train,y_test,X_raw_train,X_raw_test=preprocess_data(model_folder='C:/Users/LENOVO/Desktop/wa-hls4ml-main/dense-all',is_graph=True,input_folder='auto_parsed_json_automlp_layers_config.csv',input_folder1='auto_parsed_json_automlp_models.csv',doing_train_test_split=False,mean=mean1,stdev=stdev1)
print('Automlp')
display_results_regressor4(X_test,X_raw_test,y_test, ["WorstLatency_hls",'IntervalMax_hls',"FF_hls", "LUT_hls", "BRAM_18K_hls", "DSP_hls"],'C:/Users/LENOVO/Desktop/wa-hls4ml-main/dense-all',True)

# ---- Cookie ----
X_train,X_test,y_train,y_test,X_raw_train,X_raw_test=preprocess_data(model_folder='C:/Users/LENOVO/Desktop/wa-hls4ml-main/dense-all',is_graph=True,input_folder='auto_parsed_json_cookie_layers_config.csv',input_folder1='auto_parsed_json_cookie_models.csv',doing_train_test_split=False,mean=mean1,stdev=stdev1)
print('Cookie')
display_results_regressor4(X_test,X_raw_test,y_test, ["WorstLatency_hls",'IntervalMax_hls',"FF_hls", "LUT_hls", "BRAM_18K_hls", "DSP_hls"],'C:/Users/LENOVO/Desktop/wa-hls4ml-main/dense-all',True)