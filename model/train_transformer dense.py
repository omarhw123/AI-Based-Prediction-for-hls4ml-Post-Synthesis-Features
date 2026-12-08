import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np
import sklearn
import sys, os
sys.path.append(os.path.dirname(os.path.abspath('C:/Users/LENOVO/Desktop/wa-hls4ml-main/data')))
from data.wa_hls4ml_data_processing_dense_transformer import preprocess_data

from transformer import TransformerRegressor
def general_train2(X_train, Masks, y_train, model, loss_function, is_graph, batch_size, test_size, epochs, name, folder, learning_rate, weight_decay, patience, cooldown, factor, min_lr, epsilon, dev):
    ''' Function for performing the training routine given the input data, model, and parameters '''
    
    # Move model to device FIRST
    model = model.to(dev)
    
    # create optimizer and scheduler based on input specifications
    adam = torch.optim.AdamW(lr=learning_rate, params=model.parameters(), weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(adam, patience=patience, cooldown=cooldown, factor=factor, min_lr=min_lr, eps=epsilon)

    # create a train and validation set
    X_only_train, X_val, y_only_train, y_val, mask_only_train, mask_val = sklearn.model_selection.train_test_split(
        X_train, y_train, Masks, random_state=40, test_size=test_size
    )

    # set up data loading - DON'T move to device here
    train_dataset = torch.utils.data.TensorDataset(
        torch.tensor(X_only_train),
        torch.tensor(mask_only_train, dtype=torch.bool),
        torch.tensor(y_only_train)
    )
    train_dataloader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size)

    val_dataset = torch.utils.data.TensorDataset(
        torch.tensor(X_val),
        torch.tensor(mask_val, dtype=torch.bool),
        torch.tensor(y_val)
    )
    val_dataloader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size)

    directory = folder + '/' + name
    train_model2(model, train_dataloader, val_dataloader, adam, loss_function, dev, epochs, True, directory)
def general_train(X_train, Masks, y_train, model, loss_function, is_graph, batch_size, test_size, epochs, name, folder, learning_rate, weight_decay, patience, cooldown, factor, min_lr, epsilon, dev):
    ''' Function for performing the training routine given the input data, model, and parameters '''
    
    # Move model to device FIRST
    model = model.to(dev)
    
    # create optimizer and scheduler based on input specifications
    adam = torch.optim.AdamW(lr=learning_rate, params=model.parameters(), weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(adam, patience=patience, cooldown=cooldown, factor=factor, min_lr=min_lr, eps=epsilon)

    # create a train and validation set
    X_only_train, X_val, y_only_train, y_val, mask_only_train, mask_val = sklearn.model_selection.train_test_split(
        X_train, y_train, Masks, random_state=40, test_size=test_size
    )

    # set up data loading - DON'T move to device here
    train_dataset = torch.utils.data.TensorDataset(
        torch.tensor(X_only_train),
        torch.tensor(mask_only_train, dtype=torch.bool),
        torch.tensor(y_only_train)
    )
    train_dataloader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size)

    val_dataset = torch.utils.data.TensorDataset(
        torch.tensor(X_val),
        torch.tensor(mask_val, dtype=torch.bool),
        torch.tensor(y_val)
    )
    val_dataloader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size)

    directory = folder + '/' + name
    train_model(model, train_dataloader, val_dataloader, adam, loss_function, dev, epochs, True, directory)
def train_model(
    model,
    train_loader,
    val_loader,
    optimizer,
    loss_fn,
    device,
    num_epochs=10,
    verbose=True,
    checkpoint_path: str = None,
):
    best_val = float('inf')
    train_losses = []
    val_losses = []
    print(device)
    # make sure checkpoint dir exists
    if checkpoint_path is not None:
        os.makedirs(checkpoint_path, exist_ok=True)

    for epoch in range(1, num_epochs + 1):
        # Training
        model.train()
        train_loss = 0.0
        for feats, pad_mask, labels in train_loader:
            feats, pad_mask, labels = feats.to(device), pad_mask.to(device), labels.to(device)
            optimizer.zero_grad()
            if len(labels.shape) == 1:
                labels = labels.unsqueeze(1)
                #print(f"After unsqueeze - labels shape: {labels.shape}")
            preds = model(feats, pad_mask)
            loss = loss_fn(preds, labels)

            loss.backward()
            

            optimizer.step()
            train_loss += loss.item() * feats.size(0)
        train_loss /= len(train_loader.dataset)
        train_losses.append(train_loss)

        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for feats, pad_mask, labels in val_loader:
                feats, pad_mask, labels = feats.to(device), pad_mask.to(device), labels.to(device)
                preds = model(feats, pad_mask)
                #print(f"Before unsqueeze - labels shape: {labels.shape}")
                if len(labels.shape) == 1:
                 labels = labels.unsqueeze(1)
                 #print(f"After unsqueeze - labels shape: {labels.shape}")
                val_loss += loss_fn(preds, labels).item() * feats.size(0)
        val_loss /= len(val_loader.dataset)
        val_losses.append(val_loss)

        if verbose:
            print(f"Epoch {epoch:2d} — Train Loss: {train_loss:.4f} | Validation Loss: {val_loss:.4f}")

        # Checkpoint if validation improved
        if checkpoint_path is not None and val_loss < best_val:
            best_val = val_loss
            ckpt_file = os.path.join(checkpoint_path, "model.pt")
            torch.save(model.state_dict(), ckpt_file)
            if verbose:
                print(f"  ↳ New best model (val={val_loss:.4f}), saved to {ckpt_file}")

    return train_losses, val_losses
def train_model2(
    model,
    train_loader,
    val_loader,
    optimizer,
    loss_fn,
    device,
    num_epochs=10,
    verbose=True,
    checkpoint_path: str = None,
):
    best_val = float('inf')
    train_losses = []
    val_losses = []
    print(device)
    # make sure checkpoint dir exists
    if checkpoint_path is not None:
        os.makedirs(checkpoint_path, exist_ok=True)

    for epoch in range(1, num_epochs + 1):
        # Training
        model.train()
        train_loss = 0.0
        for feats, pad_mask, labels in train_loader:
            feats, pad_mask, labels = feats.to(device), pad_mask.to(device), labels.to(device)
            optimizer.zero_grad()
            if len(labels.shape) == 1:
                labels = labels.unsqueeze(1)
                #print(f"After unsqueeze - labels shape: {labels.shape}")
            preds = model(feats, pad_mask)
            loss = loss_fn(preds, labels)

            loss.backward()
            

            optimizer.step()
            train_loss += loss.item() * feats.size(0)
        train_loss /= len(train_loader.dataset)
        train_losses.append(train_loss)

        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for feats, pad_mask, labels in val_loader:
                feats, pad_mask, labels = feats.to(device), pad_mask.to(device), labels.to(device)
                preds = model(feats, pad_mask)
                #print(f"Before unsqueeze - labels shape: {labels.shape}")
                if len(labels.shape) == 1:
                 labels = labels.unsqueeze(1)
                 #print(f"After unsqueeze - labels shape: {labels.shape}")
                val_loss += loss_fn(preds, labels).item() * feats.size(0)
        val_loss /= len(val_loader.dataset)
        val_losses.append(val_loss)

        if verbose:
            print(f"Epoch {epoch:2d} — Train Loss: {train_loss:.4f} | Validation Loss: {val_loss:.4f}")

        # Checkpoint if validation improved
        if checkpoint_path is not None and val_loss < best_val:
            best_val = val_loss
            ckpt_file = os.path.join(checkpoint_path, "model.pt")
            torch.save(model.state_dict(), ckpt_file)
            if verbose:
                print(f"  ↳ New best model (val={val_loss:.4f}), saved to {ckpt_file}")

    return train_losses, val_losses
def train_regressor(X_train, y_train,Masks, output_features, folder_name, is_graph, dev = "cpu"):
    ''' Train regression models for all features '''

    test_size = .125
    batch = 512
    epochs = 100

    learning_rate = 0.001
    weight_decay = 0.001
    patience = 10
    cooldown = 6
    factor = 0.5
    min_lr = 0.000000001
    epsilon = 0.000001

    if is_graph:
        epochs = 350
        batch = 512
        learning_rate = 0.001 
        patience = 10
        cooldown = 6
        factor = 0.5
        min_lr = 1e-10
        epsilon = 1e-10
        weight_decay = 0.001

    i = 0
    for feature in output_features:

        # Train regression model to target individual output feature
        print("Training " + feature + "...")
        print(type(y_train))
        y_train_feature = y_train[:, i]

        i += 1
        
        name = 'regression_'+feature

        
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

        loss_function = torch.nn.MSELoss()


        general_train(X_train, Masks,y_train_feature, model, loss_function, is_graph, batch, test_size, epochs, name, folder_name, learning_rate, weight_decay, patience, cooldown, factor, min_lr, epsilon, dev)


def train_regressor2(X_train, y_train,Masks, output_features, folder_name, is_graph, dev = "cpu"):
    ''' Train regression models for all features '''

    test_size = .125
    batch = 512
    epochs = 200

    learning_rate = 0.001
    weight_decay = 0.001
    patience = 10
    cooldown = 6
    factor = 0.5
    min_lr = 0.000000001
    epsilon = 0.000001

    if is_graph:
        epochs = 200
        batch = 512
        learning_rate = 0.001 
        patience = 10
        cooldown = 6
        factor = 0.5
        min_lr = 1e-10
        epsilon = 1e-10
        weight_decay = 0.001

    i = 0
    

        # Train regression model to target individual output feature
    print("Training "  + "...")
    print(type(y_train))
    y_train_feature = y_train

    i += 1
        
    name = 'all'

        
    model = TransformerRegressor(
     feature_dim=27,
     embed_dim=512,
     num_heads=8,
     ff_dim=512,
     num_layers=2,
     output_dim=6,
     max_layers=51,
     dropout=0.1
)

    loss_function = torch.nn.MSELoss()


    general_train(X_train, Masks,y_train_feature, model, loss_function, is_graph, batch, test_size, epochs, name, folder_name, learning_rate, weight_decay, patience, cooldown, factor, min_lr, epsilon, dev)

X_train,X_test,y_train,y_test,X_raw_train,X_raw_test,Masks=preprocess_data(model_folder='C:/Users/LENOVO/Desktop/wa-hls4ml-main/dense-transformer-new-2',is_graph=False,input_folder='auto_parsed_json_densetrain_layers_config.csv',input_folder1='auto_parsed_json_densetrain_models.csv',doing_train_test_split=False)
train_regressor2(X_train,y_train,Masks,["WorstLatency_hls",'IntervalMax_hls',"FF_hls", "LUT_hls", "BRAM_18K_hls", "DSP_hls"],'C:/Users/LENOVO/Desktop/wa-hls4ml-main/dense-transformer-new-2',False,'cuda')