import numpy as np
import torch

import sys, os
import time
from transformer import TransformerRegressor
sys.path.append(os.path.dirname(os.path.abspath('C:/Users/LENOVO/Desktop/wa-hls4ml-main/data')))
sys.path.append(os.path.dirname(os.path.abspath('C:/Users/LENOVO/Desktop/wa-hls4ml-main/plots')))

import math
import copy
import wa_hls4ml_model_copy
import data.wa_hls4ml_data_plot as wa_hls4ml_data_plot
from data.wa_hls4ml_data_processing_all_transformer import preprocess_data
from model.wa_hls4ml_model_copy import save_model
from plots.Plot_Conv import plot_rpe_boxplot,plot_single_predicted_vs_actual_log1,plot_single_predicted_vs_actual_log2,generate_single_hls_boxplot


from torch_geometric import loader as gloader

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, confusion_matrix



def calculate_metrics_per_feature(y_true, y_pred, output_features=None):
    n_outputs = y_true.shape[1]
    metrics_dict = {}
    for i in range(n_outputs):
        print(f"\n--- Metrics for {output_features[i] if output_features else f'Feature {i}'} ---")
        metrics = calculate_metrics(y_true[:, i], y_pred[:, i])
        metrics_dict[output_features[i] if output_features else f'Feature_{i}'] = metrics
    return metrics_dict

def calculate_metrics(y_true, y_pred):
    '''Calculate MAE, MSE, RMSE, R^2, and SMAPE'''
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    smape = (100 / len(y_true)) * np.sum(
        2 * np.abs(y_pred - y_true) / (np.abs(y_true) + np.abs(y_pred) + 1e-8)
    )
    print(f'Symmetric mean absolute percentage error (SMAPE): {smape:.4f}')
    #print(f'Mean Absolute Error (MAE): {mae:.4f}')
    #print(f'Mean Squared Error (MSE): {mse:.4f}')
    print(f'Root Mean Squared Error (RMSE): {rmse:.4f}')
    print(f'R-squared (R2 Score): {r2:.4f}')
    return dict(smape=smape, mae=mae, mse=mse, rmse=rmse, r2=r2)
def display_results_regressor(X_test, X_raw_test, Masks,y_test, output_features, folder_name, is_graph):
    ''' Display the results of the regression models '''

    y_pred = np.empty(y_test.shape)
    test_dataset = torch.utils.data.TensorDataset(
    torch.tensor(X_test, dtype=torch.float32),
    torch.tensor(Masks, dtype=torch.bool),
    torch.tensor(y_test, dtype=torch.float32)
   )
    test_loader = torch.utils.data.DataLoader(
    test_dataset, 
    batch_size=2000,  # Can be larger than training batch
    shuffle=False      # No need to shuffle for testing
)


    #mean = np.load("C:/Users/LENOVO/Desktop/wa-hls4ml-main/conv1d-3/meantarget.npy")
    #std  = np.load("C:/Users/LENOVO/Desktop/wa-hls4ml-main/conv1d-3/stdevtarget.npy")
    #print(mean)
    #mean = mean.to('cpu')
    #std = std.to('cpu')

    i = 0
    for feature in output_features:
        model = TransformerRegressor(
     feature_dim=37,
     embed_dim=512,
     num_heads=8,
     ff_dim=512,
     num_layers=2,
     output_dim=1,
     max_layers=51,
     dropout=0.1
)      
        
        feature_dir = os.path.join(folder_name, 'regression_'+feature)
        ckpt=os.path.join(feature_dir, "model.pt")
        checkpoint=torch.load(ckpt)
        model.load_state_dict(checkpoint)
        model.to("cpu")
        model.eval()
        all_preds=[]
        all_labels=[]
        with torch.no_grad():
            # Predict the output of this specific feature for X_test
          for batch_idx, (feats, pad_mask, labels) in enumerate(test_loader):
            # Move to device
             feats = feats.to('cpu')
             pad_mask = pad_mask.to('cpu')
             labels = labels.to('cpu')

             y_pred_norm = model(feats,pad_mask).detach().numpy()
             y_pred_norm = y_pred_norm[:, 0]
             all_preds.append(y_pred_norm)
             all_labels.append(labels)
             #y_pred_norm=torch.tensor(y_pred_norm)
            # ---- INVERSE NORMALIZATION ----
            #y_pred_log = y_pred_norm * std[i] + mean[i]
            #y_pred_log=torch.tensor(y_pred_log)
            # ---- INVERSE LOG SCALING ----
            
             #y_pred_real = torch.exp(y_pred_norm)-1e-8
          y_pred_norm = np.concatenate(all_preds, axis=0)  
          y_pred_norm=torch.tensor(y_pred_norm)
          y_pred_real = torch.exp(y_pred_norm)-1e-8
          all_labels=np.concatenate(all_labels, axis=0)
          all_labels=torch.tensor(all_labels)
          print('norm',y_pred_norm.shape)
          print('real',torch.tensor(all_labels[:,i]).shape)
          
          print("Part " + feature + ": " + str(y_pred_norm.shape))
          print(torch.sqrt(torch.nn.functional.mse_loss(torch.tensor(y_pred_real), torch.tensor(all_labels[:, i]))))
          calculate_metrics(y_test[:,i], np.array(y_pred_real))


        # Consolidate feature predictions
        y_pred[:, i] = y_pred_real
        
        i+=1
       

    # Calculate metrics
    calculate_metrics(y_test, y_pred)

def display_results_regressor2(X_test, X_raw_test, Masks,y_test, output_features, folder_name, is_graph):
    ''' Display the results of the regression models '''

    y_pred = np.empty(y_test.shape)
    test_dataset = torch.utils.data.TensorDataset(
    torch.tensor(X_test, dtype=torch.float32),
    torch.tensor(Masks, dtype=torch.bool),
    torch.tensor(y_test, dtype=torch.float32)
   )
    test_loader = torch.utils.data.DataLoader(
    test_dataset, 
    batch_size=2000,  # Can be larger than training batch
    shuffle=False      # No need to shuffle for testing
)


    mean = np.load("C:/Users/LENOVO/Desktop/wa-hls4ml-main/all-transformer/meantarget.npy")
    std  = np.load("C:/Users/LENOVO/Desktop/wa-hls4ml-main/all-transformer/stdevtarget.npy")
    #print(mean)
    #mean = mean.to('cpu')
    #std = std.to('cpu')

    i = 0
    for feature in output_features:
        model = TransformerRegressor(
     feature_dim=41,
     embed_dim=512,
     num_heads=8,
     ff_dim=512,
     num_layers=2,
     output_dim=6,
     max_layers=51,
     dropout=0.1
)      
        
        feature_dir = os.path.join(folder_name, 'all')
        ckpt=os.path.join(feature_dir, "model.pt")
        checkpoint=torch.load(ckpt)
        model.load_state_dict(checkpoint)
        model.to("cpu")
        model.eval()
        all_preds=[]
        all_labels=[]
        with torch.no_grad():
            # Predict the output of this specific feature for X_test
          for batch_idx, (feats, pad_mask, labels) in enumerate(test_loader):
            # Move to device
             feats = feats.to('cpu')
             pad_mask = pad_mask.to('cpu')
             labels = labels.to('cpu')

             y_pred_norm = model(feats,pad_mask).detach().numpy()
             y_pred_norm = y_pred_norm[:, i]
             all_preds.append(y_pred_norm)
             all_labels.append(labels)
             #y_pred_norm=torch.tensor(y_pred_norm)
            # ---- INVERSE NORMALIZATION ----
             #y_pred_log = y_pred_norm * std[i] + mean[i]
             #y_pred_log=torch.tensor(y_pred_log)
            # ---- INVERSE LOG SCALING ----
            
             #y_pred_real = torch.exp(y_pred_norm)-1e-8
          y_pred_norm = np.concatenate(all_preds, axis=0)  
          y_pred_norm=torch.tensor(y_pred_norm)
          y_pred_log = y_pred_norm * std[i] + mean[i]
          y_pred_log=torch.tensor(y_pred_log)
          y_pred_real = torch.exp(y_pred_log)-1e-8
          all_labels=np.concatenate(all_labels, axis=0)
          all_labels=torch.tensor(all_labels)
          print('norm',y_pred_norm.shape)
          print('real',torch.tensor(all_labels[:,i]).shape)
          ft=feature
          if feature=="WorstLatency_hls":
             ft="Latency"
          elif feature=="IntervalMax_hls":
             ft="II"
          elif feature=="DSP_hls":
             ft="DSP"
          print("Part " + feature + ": " + str(y_pred_norm.shape))
          print(torch.sqrt(torch.nn.functional.mse_loss(torch.tensor(y_pred_real), torch.tensor(all_labels[:, i]))))
          calculate_metrics(y_test[:,i], np.array(y_pred_real))
          #plot_rpe_boxplot(y_pred=y_pred_real,y_true=y_test[:,i],save_path='C:/Users/LENOVO/Desktop/wa-hls4ml-main/all-transformer',feature_name=ft)
          #plot_single_predicted_vs_actual_log(y_pred=y_pred_real,y_true=y_test[:,i],save_path='C:/Users/LENOVO/Desktop/wa-hls4ml-main/all-transformer',feature_name=ft)


        # Consolidate feature predictions
        y_pred[:, i] = y_pred_real
        
        i+=1
def display_results_regressor3(
    X_test, X_raw_test, Masks, y_test, output_features, folder_name, is_graph
):
    """Display the results of the regression models - evaluates model once for all features

    and compiles clean target vectors for standalone boxplot visualization.
    """
    # Create test dataset and loader
    test_dataset = torch.utils.data.TensorDataset(
        torch.tensor(X_test, dtype=torch.float32),
        torch.tensor(Masks, dtype=torch.bool),
        torch.tensor(y_test, dtype=torch.float32),
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=2000, shuffle=False
    )

    # Load normalization parameters
    mean = np.load(
        "C:/Users/LENOVO/Desktop/wa-hls4ml-main/all-transformer-3/meantarget.npy"
    )
    std = np.load(
        "C:/Users/LENOVO/Desktop/wa-hls4ml-main/all-transformer-3/stdevtarget.npy"
    )

    # Load model once
    print("Loading model...")
    model = TransformerRegressor(
        feature_dim=44,
        embed_dim=512,
        num_heads=8,
        ff_dim=512,
        num_layers=2,
        output_dim=6,  # Output all 6 features at once
        max_layers=51,
        dropout=0.1,
    )

    feature_dir = os.path.join(folder_name, 'all')
    ckpt = os.path.join(feature_dir, "model.pt")
    checkpoint = torch.load(ckpt, map_location="cpu")
    model.load_state_dict(checkpoint)
    model.to("cpu")
    model.eval()

    # Storage for all predictions
    all_predictions_norm = []
    all_labels = []
    samples=len(y_test)
    start=time.perf_counter()
    print("Running inference...")
    with torch.no_grad():
        for batch_idx, (feats, pad_mask, labels) in enumerate(test_loader):
            feats = feats.to("cpu")
            pad_mask = pad_mask.to("cpu")
            labels = labels.to("cpu")

            # Model predicts all 6 outputs at once
            y_pred_norm = (
                model(feats, pad_mask).detach().numpy()
            )  # Shape: (batch_size, 6)

            all_predictions_norm.append(y_pred_norm)
            all_labels.append(labels.numpy())
    end=time.perf_counter()
    total_inference_s=end-start
    throughput=samples/total_inference_s
    print(f"\n--- Inference Timing ---")
    print(f"Total inference time : {total_inference_s:.4f} s for {samples} samples")
    #print(f"Per-sample latency   : {per_sample_ms:.4f} ms")
    print(f"Throughput           : {throughput:.1f} samples/s")
    # Concatenate all batches
    all_predictions_norm = np.concatenate(
        all_predictions_norm, axis=0
    )  # Shape: (total_samples, 6)
    all_labels = np.concatenate(
        all_labels, axis=0
    )  # Shape: (total_samples, 6)

    print(f"Total samples: {len(all_predictions_norm)}")
    print(f"Predictions shape: {all_predictions_norm.shape}")
    print(f"Labels shape: {all_labels.shape}")

    # Initialize storage container structured for the plotting pipeline
    compiled_results = {}

    # Feature mapping synchronized with acronym glossary labels
    feature_name_map = {
        "WorstLatency_hls": "Cycles",
        "IntervalMax_hls": "II",
        "DSP_hls": "DSP",
        "BRAM_18K_hls": "BRAM",
        "FF_hls": "FF",
        "LUT_hls": "LUT",
    }

    # Process each feature
    for i, feature in enumerate(output_features):
        ft_lbl = feature_name_map.get(feature, feature)

        print(f"\n{'='*50}")
        print(f"Processing feature: {feature} ({ft_lbl})")
        print(f"{'='*50}")

        # Inverse normalization
        y_pred_norm_feature = all_predictions_norm[:, i]
        y_pred_log = y_pred_norm_feature * std[i] + mean[i]

        # Inverse log scaling
        y_pred_real = np.exp(y_pred_log) - 1e-8

        # Get ground truth for this feature
        y_true_feature = all_labels[:, i]

        # Calculate metrics
        calculate_metrics(y_true_feature, y_pred_real)

        # Populate structured output dictionary mapping for this execution run
        compiled_results[ft_lbl] = (y_true_feature, y_pred_real)
        #plot_single_predicted_vs_actual_log1(y_pred=y_pred_real,y_true=y_test[:,i],save_path='C:/Users/LENOVO/Desktop/wa-hls4ml-main/exemplar-transformer-2',feature_name=ft_lbl)

    generate_single_hls_boxplot(
    model_results=compiled_results,
    model_name="Transformer",
    save_path="C:/Users/LENOVO/Desktop/wa-hls4ml-main/exemplar-transformer-2/transformer_box.pdf",
)
mean1 = np.load('C:/Users/LENOVO/Desktop/wa-hls4ml-main/all-transformer-3' + "/mean.npy")
stdev1 = np.load('C:/Users/LENOVO/Desktop/wa-hls4ml-main/all-transformer-3' + "/stdev.npy")
X_train,X_test,y_train,y_test,X_raw_train,X_raw_test,Masks=preprocess_data(model_folder='C:/Users/LENOVO/Desktop/wa-hls4ml-main/all-transformer-3',is_graph=False,input_folder='auto_parsed_json_alltest2_layers_config.csv',input_folder1='auto_parsed_json_alltest2_models.csv',doing_train_test_split=False,dev='cuda',mean=mean1,stdev=stdev1)
#X_test2     = np.concatenate((X_test[0:15161],     X_test[19021:]),     axis=0)
#X_rawtest2  = np.concatenate((X_raw_test[0:15161], X_raw_test[19021:]), axis=0)

# --- FIX FOR NUMPY ARRAYS (Use np.concatenate) ---
#y_test2 = np.concatenate((y_test[0:15161], y_test[19021:]), axis=0)

# --- ASSIGN COPIES SAFELY ---
#X_test = X_test2.copy() if hasattr(X_test2, 'copy') else list(X_test2)
#y_test = y_test2.copy()
#Masks2 = np.concatenate((Masks[0:15161], Masks[19021:]), axis=0)  # if Masks is a uniform array
# or, if Masks is a list:
# Masks2 = list(Masks)[0:15161] + list(Masks)[19021:]
#Masks = Masks2.copy()

targets = ["WorstLatency_hls", 'IntervalMax_hls', "FF_hls", "LUT_hls", "BRAM_18K_hls", "DSP_hls"]


display_results_regressor3(
        X_test[0:92933],
        X_raw_test[0:92933],
        Masks[0:92933],
        y_test[0:92933],
        targets,
        'C:/Users/LENOVO/Desktop/wa-hls4ml-main/all-transformer-3',
        False
)
    







