import numpy as np
import torch

import sys, os

from transformer import TransformerRegressor
sys.path.append(os.path.dirname(os.path.abspath('C:/Users/LENOVO/Desktop/wa-hls4ml-main/data')))
sys.path.append(os.path.dirname(os.path.abspath('C:/Users/LENOVO/Desktop/wa-hls4ml-main/plots')))
import math
import copy
import wa_hls4ml_model_copy
import data.wa_hls4ml_data_plot as wa_hls4ml_data_plot
from data.wa_hls4ml_data_processing_dense_transformer import preprocess_data
from model.wa_hls4ml_model_copy import save_model
from plots.Plot_Conv import plot_single_predicted_vs_actual_log1,generate_single_hls_boxplot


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


    mean = np.load("C:/Users/LENOVO/Desktop/wa-hls4ml-main/dense-transformer-final/meantarget.npy")
    std  = np.load("C:/Users/LENOVO/Desktop/wa-hls4ml-main/dense-transformer-final/stdevtarget.npy")
    #print(mean)
    #mean = mean.to('cpu')
    #std = std.to('cpu')

    i = 0
    for feature in output_features:
        model = TransformerRegressor(
     feature_dim=28,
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
          #y_pred_log = y_pred_norm * std[i] + mean[i]
          #y_pred_log=torch.tensor(y_pred_log)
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


    mean = np.load("C:/Users/LENOVO/Desktop/wa-hls4ml-main/dense-transformer-new/meantarget.npy")
    std  = np.load("C:/Users/LENOVO/Desktop/wa-hls4ml-main/dense-transformer-new/stdevtarget.npy")
    #print(mean)
    #mean = mean.to('cpu')
    #std = std.to('cpu')

    i = 0
    for feature in output_features:
        model = TransformerRegressor(
     feature_dim=28,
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
             y_pred_norm=torch.tensor(y_pred_norm)
            # ---- INVERSE NORMALIZATION ----
             y_pred_log = y_pred_norm * std[i] + mean[i]
             y_pred_log=torch.tensor(y_pred_log)
            # ---- INVERSE LOG SCALING ----
            
             y_pred_real = torch.exp(y_pred_log)-1e-8
          y_pred_norm = np.concatenate(all_preds, axis=0)  
          y_pred_norm=torch.tensor(y_pred_norm)
          #y_pred_log = y_pred_norm * std[i] + mean[i]
          #y_pred_log=torch.tensor(y_pred_norm)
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
def display_results_regressor3(X_test, X_raw_test, Masks, y_test, output_features, folder_name, is_graph):
    ''' Display the results of the regression models - evaluates model once for all features '''
    
    # Create test dataset and loader
    test_dataset = torch.utils.data.TensorDataset(
        torch.tensor(X_test, dtype=torch.float32),
        torch.tensor(Masks, dtype=torch.bool),
        torch.tensor(y_test, dtype=torch.float32)
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset, 
        batch_size=2000,
        shuffle=False
    )
    
    # Load normalization parameters
    mean = np.load("C:/Users/LENOVO/Desktop/wa-hls4ml-main/dense-transformer-new/meantarget.npy")
    std = np.load("C:/Users/LENOVO/Desktop/wa-hls4ml-main/dense-transformer-new/stdevtarget.npy")
    
    # Load model once
    print("Loading model...")
    model = TransformerRegressor(
        feature_dim=28,
        embed_dim=512,
        num_heads=8,
        ff_dim=512,
        num_layers=2,
        output_dim=6,  # Output all 6 features at once
        max_layers=51,
        dropout=0.1
    )
    
    feature_dir = os.path.join(folder_name, 'all')
    ckpt = os.path.join(feature_dir, "model.pt")
    checkpoint = torch.load(ckpt, map_location='cpu')
    model.load_state_dict(checkpoint)
    model.to("cpu")
    model.eval()
    
    # Storage for all predictions
    all_predictions_norm = []
    all_labels = []
    
    print("Running inference...")
    with torch.no_grad():
        for batch_idx, (feats, pad_mask, labels) in enumerate(test_loader):
            feats = feats.to('cpu')
            pad_mask = pad_mask.to('cpu')
            labels = labels.to('cpu')
            
            # Model predicts all 6 outputs at once
            y_pred_norm = model(feats, pad_mask).detach().numpy()  # Shape: (batch_size, 6)
            
            all_predictions_norm.append(y_pred_norm)
            all_labels.append(labels.numpy())
    
    # Concatenate all batches
    all_predictions_norm = np.concatenate(all_predictions_norm, axis=0)  # Shape: (total_samples, 6)
    all_labels = np.concatenate(all_labels, axis=0)  # Shape: (total_samples, 6)
    
    print(f"Total samples: {len(all_predictions_norm)}")
    print(f"Predictions shape: {all_predictions_norm.shape}")
    print(f"Labels shape: {all_labels.shape}")
    
    # Initialize array for final predictions (original scale)
    y_pred_all = np.empty(all_labels.shape)
    
    # Process each feature
    for i, feature in enumerate(output_features):
        print(f"\n{'='*50}")
        print(f"Processing feature: {feature}")
        print(f"{'='*50}")
        
        # Inverse normalization
        y_pred_norm_feature = all_predictions_norm[:, i]
        #y_pred_log = y_pred_norm_feature * std[i] + mean[i]
        
        # Inverse log scaling (if you used log transform during training)
        y_pred_log = y_pred_norm_feature * std[i] + mean[i]
            #y_pred_log=torch.tensor(y_pred_log)
        y_pred_real = np.exp(y_pred_log) - 1e-8
        
        # Store in final array
        y_pred_all[:, i] = y_pred_real
        
        # Get ground truth for this feature
        y_true_feature = all_labels[:, i]
        
        # Print shapes
        print(f"Predictions shape: {y_pred_real.shape}")
        print(f"Ground truth shape: {y_true_feature.shape}")
        
        # Calculate and print metrics
        rmse = np.sqrt(mean_squared_error(y_true_feature, y_pred_real))
        print(f"RMSE: {rmse:.4f}")
        
        calculate_metrics(y_true_feature, y_pred_real)
        
        # Plotting
        feature_name_map = {
            "WorstLatency_hls": "Latency",
            "IntervalMax_hls": "II",
            "DSP_hls": "DSP",
            'BRAM_18K_hls':"BRAM"
        }
        plot_feature_name = feature_name_map.get(feature, feature)
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def _build_results_ppt(results_for_ppt, ppt_path):
    prs = Presentation()
    slide_layout = prs.slide_layouts[0] if len(prs.slide_layouts) > 0 else None

    for i in range(0, len(results_for_ppt), 2):
        slide = prs.slides.add_slide(slide_layout)
        title_box = slide.shapes.add_textbox(Inches(0.5), Inches(0.2), Inches(9.0), Inches(0.5))
        title_tf = title_box.text_frame
        title_tf.text = "Regression Results"
        title_tf.paragraphs[0].font.size = Pt(24)
        title_tf.paragraphs[0].font.bold = True

        for j, result in enumerate(results_for_ppt[i:i+2]):
            left = Inches(0.5 + 4.65 * j)
            top = Inches(1.0)
            width = Inches(4.2)
            height = Inches(4.0)
            textbox = slide.shapes.add_textbox(left, top, width, height)
            tf = textbox.text_frame
            tf.clear()
            p = tf.paragraphs[0]
            p.text = result["name"]
            p.font.bold = True
            p.font.size = Pt(18)
            p = tf.add_paragraph()
            p.text = f"R2: {result['R2']:.4f}"
            p = tf.add_paragraph()
            p.text = f"SMAPE: {result['SMAPE']:.4f}"
            p = tf.add_paragraph()
            p.text = f"MAE: {result['MAE']:.4f}"
            p = tf.add_paragraph()
            p.text = f"MSE: {result['MSE']:.4f}"
            p = tf.add_paragraph()
            p.text = f"RMSE: {result['RMSE']:.4f}"
            p = tf.add_paragraph()
            p.text = f"Samples: {result['n']}"

    prs.save(ppt_path)


def _smape(y_true, y_pred):
    denom = np.abs(y_true) + np.abs(y_pred)
    # avoid divide-by-zero
    diff = np.where(denom == 0, 0.0, 2.0 * np.abs(y_pred - y_true) / denom)
    return 100.0 * np.mean(diff)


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
        "C:/Users/LENOVO/Desktop/wa-hls4ml-main/dense-transformer-new/meantarget.npy"
    )
    std = np.load(
        "C:/Users/LENOVO/Desktop/wa-hls4ml-main/dense-transformer-new/stdevtarget.npy"
    )

    # Load model once
    print("Loading model...")
    model = TransformerRegressor(
        feature_dim=28,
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
        plot_single_predicted_vs_actual_log1(y_pred=y_pred_real,y_true=y_test[:,i],save_path='C:/Users/LENOVO/Desktop/wa-hls4ml-main/dense-transformer-new',feature_name=ft_lbl)

    generate_single_hls_boxplot(
    model_results=compiled_results,
    model_name="Transformer",
    save_path="C:/Users/LENOVO/Desktop/wa-hls4ml-main/dense-transformer-new/transformer_box.pdf",
)     
        
mean1 = np.load('C:/Users/LENOVO/Desktop/wa-hls4ml-main/dense-transformer-new' + "/mean.npy")
stdev1 = np.load('C:/Users/LENOVO/Desktop/wa-hls4ml-main/dense-transformer-new' + "/stdev.npy")

# ---- Jet ----
print('Jet')
X_train,X_test,y_train,y_test,X_raw_train,X_raw_test,Masks=preprocess_data(model_folder='C:/Users/LENOVO/Desktop/wa-hls4ml-main/dense-transformer-new',is_graph=False,input_folder='auto_parsed_json_exemplar_layers_config.csv',input_folder1='auto_parsed_json_exemplar_models.csv',doing_train_test_split=False,dev='cuda',mean=mean1,stdev=stdev1)
display_results_regressor3(X_test,X_raw_test,Masks,y_test,["WorstLatency_hls",'IntervalMax_hls',"FF_hls", "LUT_hls", "BRAM_18K_hls", "DSP_hls"],'C:/Users/LENOVO/Desktop/wa-hls4ml-main/dense-transformer-new',False)

# ---- Quarks ----
