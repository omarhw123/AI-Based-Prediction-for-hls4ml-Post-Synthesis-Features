import pandas as pd
import numpy as np
import torch
import sklearn.model_selection

import torch_geometric as pyg
from torch_geometric.data import Data
        
#from data.wa_hls4ml_json_to_csv import parse_file

import os
import sys
import math

# current I/O:
#   inputs: d_in, d_2,	d_out, prec, rf, strategy
#   outputs: TargetClockPeriod_hls,	WorstLatency_hls, IntervalMax_hls, FF_hls, LUT_hls, BRAM_18K_hls, DSP_hls, hls_synth_success

def preprocess_data_from_csv(model_folder, csv_file, csv_file2,input_features, output_features, _binary_feature_names, _numeric_feature_names, _categorical_feature_names, special_feature_names, presaved_mean = None, presaved_stdev = None):
    ''' Extract data from a CSV, and preprocess that data '''

    # Step 1: Read the CSV file
    df = pd.read_csv(csv_file)
    df1=pd.read_csv(csv_file2)
    df.fillna(-1)
    df1.fillna(-1)
    preprocessed_data = []
    #print(_numeric_feature_names)
    processing_input = True
    i=0
    for sel_feature_names in [input_features, output_features, input_features]: 
        # Do input features twice to get normalized and non-normalized values
        binary_feature_names = [item for item in _binary_feature_names if item in sel_feature_names]
        numeric_feature_names = [item for item in _numeric_feature_names if item in sel_feature_names]
        categorical_feature_names = [item for item in _categorical_feature_names if item in sel_feature_names]
        #print('numeric here',numeric_feature_names)
        #print('main',i)
        #print(sel_feature_names)
        # Step 2: Split the DataFrame into input and output DataFrames
        if i==0 or i==2:
        
          sel_feature_names1=[c for c in sel_feature_names if c in df.columns]
          sel_feature_names2=[c for c in sel_feature_names if c in df1.columns]
          #print(sel_feature_names1)
          #print(sel_feature_names2)
          input_data = df[sel_feature_names1]
          
          input_data1 = df1[sel_feature_names2]
          merged=pd.merge(input_data,input_data1,on='model_number',how='inner')

        # Steps 3-6: Process binary, numeric, and categorical features
          preprocessed_inputs = preprocess_features1(merged,binary_feature_names, numeric_feature_names, categorical_feature_names, presaved_mean, presaved_stdev, model_folder, processing_input)
          processing_input = False
        
        # Step 7: Convert the preprocessed data to numpy arrays
          #preprocessed_inputs = preprocessed_inputs.numpy()
          preprocessed_data.append(preprocessed_inputs)
        else:
            #print('here',sel_feature_names)
            input_data=df1[sel_feature_names]

            preprocessed_inputs = preprocess_features(input_data,binary_feature_names, numeric_feature_names, categorical_feature_names, presaved_mean, presaved_stdev, model_folder, processing_input)
            #preprocessed_inputs = preprocessed_inputs.numpy()
            #preprocessed_inputs=np.array(preprocessed_inputs)
            preprocessed_data.append(preprocessed_inputs)
            
        i+=1
    X=[]
    Y=[]
    Raw=[]
    idx=0
    for i in preprocessed_data[0]:
        X_curr=[]
        for j in i:
           
            h=np.nan_to_num(j, nan=-1)
            X_curr.append(h)
        X.append(X_curr)
            
    for i in preprocessed_data[1]:
        X_curr=[]
        for j in i:
            h=np.nan_to_num(j, nan=-1)
            X_curr.append(h)
        Y.append(X_curr)
        
    for i in preprocessed_data[2]:
        X_curr=[]
        for j in i:
            h=np.nan_to_num(j, nan=-1)
            X_curr.append(h)
        Raw.append(X_curr)
    
   
    return X, np.array(Y),Raw
def preprocess_features(data, binary_feature_names, numeric_feature_names, categorical_feature_names, presaved_mean, presaved_stdev, model_folder, processing_input=True):
    ''' Preprocess features '''
    preprocessed = []
    
    # Step 3: Process numeric features
    if numeric_feature_names:
        for name in numeric_feature_names:
            data[name] = pd.to_numeric(data[name], errors='coerce')
        #print("Numerical features processed, top values:")
        print(data[numeric_feature_names].head())
        if processing_input:
            tensorized_val = torch.tensor(data[numeric_feature_names].astype('float32').values)
            if presaved_mean is not None and presaved_stdev is not None:
                overall_mean = torch.tensor(presaved_mean)
                overall_stdev = torch.tensor(presaved_stdev)
            else:
                overall_mean, overall_stdev = tensorized_val.mean(dim=0), tensorized_val.std(dim=0)
                if not os.path.exists(model_folder):
                    os.makedirs(model_folder)
                np.save(model_folder+"/mean.npy", overall_mean.numpy())
                np.save(model_folder+"/stdev.npy", overall_stdev.numpy())

            mean, stdev = overall_mean.broadcast_to(tensorized_val.shape), overall_stdev.broadcast_to(tensorized_val.shape)

            numeric_normalized = (tensorized_val-mean)/stdev
        else:
            numeric_normalized = torch.tensor(data[numeric_feature_names].values.astype('float32'))
            numeric_normalized=torch.log(numeric_normalized+1e-8)
            overall_mean, overall_stdev = numeric_normalized.mean(dim=0), numeric_normalized.std(dim=0)
            mean, stdev = overall_mean.broadcast_to(numeric_normalized.shape), overall_stdev.broadcast_to(numeric_normalized.shape)
            if not os.path.exists(model_folder):
                os.makedirs(model_folder)
                
            np.save(model_folder+"/meantarget.npy", overall_mean.numpy())
            np.save(model_folder+"/stdevtarget.npy", overall_stdev.numpy())
            result = (numeric_normalized-mean)/stdev  # Shape: (3,)
            result=numeric_normalized

# Final result:
# - Columns 0-2: normalized
# - Columns 3-5: original values
        preprocessed.append(result)
        print(result)
    # Step 4: Process binary features
    if binary_feature_names:
        for name in binary_feature_names:
            value = data[name].astype(bool).astype('float32')
            value = torch.tensor(value).unsqueeze(1)
            # value = torch.tensor(2*value - 1).unsqueeze(1)
            
            preprocessed.append(value)

    # Step 5: Process categorical features
    if categorical_feature_names:
        for name in categorical_feature_names:
            vocab = sorted(set(data[name][1:])) #Exclude header

            # skip this if we trivially have but one data point
            if len(vocab) == 1: 
                continue
            if type(vocab[0]) is str:
                # change strings to integers
                i = 0
                for word in vocab:
                    data[name] = data[name].replace(word, i)
                    i += 1

            numbered_data = torch.tensor(data[name])

            one_hot = torch.zeros(numbered_data.shape[0], len(vocab))
            one_hot.scatter_(1, numbered_data.unsqueeze(1), 1.0)

            print("Categorical feature processed, shape:")
            #print(data[name].shape)
            preprocessed.append(one_hot)

    # Step 6: Concatenate all processed features
    preprocessed_data = torch.cat(preprocessed, dim=1)
    return preprocessed_data

def preprocess_features1(
    data,
    binary_feature_names,
    numeric_feature_names,
    categorical_feature_names,
    presaved_mean,
    presaved_stdev,
    model_folder,
    processing_input=True
):
    '''
    Preprocess features and group layers by model_number.
    Returns: List[Tensor], one tensor per model
    '''

    preprocessed = []
    model_numbers = torch.tensor(
    data["model_number"].values, dtype=torch.long
)
    numeric_features_no_id = [
    f for f in numeric_feature_names if f != "model_number"
]

    # --------------------------------------------------
    # Step 1: Numeric features
    # --------------------------------------------------
    if numeric_feature_names:
        for name in numeric_feature_names:
            data[name] = pd.to_numeric(data[name], errors='coerce')
        #print(data[numeric_feature_names].head())
        tensorized_val = torch.tensor(
            data[numeric_features_no_id].astype('float32').values
        )

        if processing_input:
            print('processing is true')
            if presaved_mean is not None and presaved_stdev is not None:
                overall_mean = torch.tensor(presaved_mean)
                overall_stdev = torch.tensor(presaved_stdev)
            else:
                overall_mean = tensorized_val.mean(dim=0)
                overall_stdev = tensorized_val.std(dim=0)
                os.makedirs(model_folder, exist_ok=True)
                np.save(model_folder + "/mean.npy", overall_mean.numpy())
                np.save(model_folder + "/stdev.npy", overall_stdev.numpy())
            overall_stdev[overall_stdev == 0] = 1.0
            mean = overall_mean.expand_as(tensorized_val)
            stdev = overall_stdev.expand_as(tensorized_val)
            

            numeric_normalized = (tensorized_val - mean) / stdev
            #print(numeric_normalized[0])
        else:
            #print('processing is false')
            numeric_normalized = tensorized_val
            #print(numeric_normalized[0])
        clk=numeric_normalized[:,-1]
        numeric_normalized=numeric_normalized[:,:-1]
        preprocessed.append(numeric_normalized)
        #print('clk',clk[0:9])
    # --------------------------------------------------
    # Step 2: Binary features
    # --------------------------------------------------
    if binary_feature_names:
        for name in binary_feature_names[:-6]:
            value = torch.tensor(
                data[name].astype(bool).astype('float32').values
            ).unsqueeze(1)
            preprocessed.append(value)

    # --------------------------------------------------
    # Step 3: Categorical features
    # --------------------------------------------------
    if categorical_feature_names:
        #print(data[categorical_feature_names].head())
        for name in categorical_feature_names:

            col = data[name].astype(str).fillna("NA")
            vocab = sorted(col.unique())

            if len(vocab) <= 1:
                continue

            vocab_dict = {v: i for i, v in enumerate(vocab)}
            indexed = col.map(vocab_dict)

            numbered_data = torch.tensor(indexed.values, dtype=torch.long)

            one_hot = torch.zeros(numbered_data.shape[0], len(vocab))
            one_hot.scatter_(1, numbered_data.unsqueeze(1), 1.0)
            print(name)
            preprocessed.append(one_hot)
    print('finished')
    if binary_feature_names:
        for name in binary_feature_names[-6:]:
            value = torch.tensor(
                data[name].astype(bool).astype('float32').values
            ).unsqueeze(1)
            preprocessed.append(value)
    # --------------------------------------------------
    # Step 4: Concatenate per-layer features
    # --------------------------------------------------
    layer_features = torch.cat(preprocessed, dim=1)
    clk=clk.unsqueeze(1)
    layer_features=torch.cat([layer_features,clk],dim=1)
    #print('layer',layer_features[0],len(layer_features[0]))
    # shape: [num_layers_total, feature_dim]

    # --------------------------------------------------
    # Step 5: Group by model_number
    # --------------------------------------------------
    
    #print('model',model_numbers[0:9])
    print('finished')
    grouped_features = []
    sorted_indices = torch.argsort(model_numbers)
    sorted_features = layer_features[sorted_indices]
    sorted_models = model_numbers[sorted_indices]
    _, counts = torch.unique_consecutive(sorted_models, return_counts=True)
    split_indices = torch.cumsum(counts, dim=0)[:-1].tolist()
    grouped_features = torch.tensor_split(sorted_features, split_indices, dim=0)
    print('finished')

    return grouped_features



def parse_json_string(json, mean_val, stdev_val):
    ''' Parse the model information out of a JSON string ''' 

    json_list = json.split('-')

    layer_number = len(json_list)
    
    raw_nodes_count = np.empty((layer_number,))
    nodes_count = np.empty((layer_number,))
    source = np.empty((layer_number-1,))
    target = np.empty((layer_number-1))

    for i in range(layer_number):

        raw_nodes_count[i] = float(json_list[i])
        nodes_count[i] = (float(json_list[i])-mean_val)/stdev_val

        if i < layer_number-1:
            source[i] = i
            target[i] = i+1

    return nodes_count.astype('float32'), source.astype('int64'), target.astype('int64'), raw_nodes_count.astype('float32')

def create_graph_tensor1(input_values, input_raw_values, mean, stdev, dev):
    ''' Turn the data into the form of a GraphTensor to allow for GNN use ''' 
    tot_layers=len(input_values)
    source = np.empty((tot_layers-1,))
    target = np.empty((tot_layers-1))
    global_features=[]
    for i in range(tot_layers):
        if i < tot_layers-1:
            source[i] = i
            target[i] = i+1
    source=source.astype('int64')
    target=target.astype('int64')
    adjacency_list = torch.einsum('ij -> ji', torch.cat((torch.tensor(source).unsqueeze(1), torch.tensor(target).unsqueeze(1)), dim = 1)).to(dev)
    node_features=[]
    
    for i in range(tot_layers):
        layer=input_values[i]
        layer_np=np.array(layer,dtype=np.float32)
        node_features.append(layer_np[:-7])
        if i==0:
            global_features=layer_np[-7:]
    #print(global_features)
    #print('node_features length',len(node_features[0]))
        
    global_features = torch.tensor(global_features).to(dev)
    nodes= torch.tensor(
        np.stack(node_features), dtype=torch.float32, device=dev
    )
    #print('node_features length',len(nodes[0]))
    edges = torch.tensor(np.ones((tot_layers-1),).astype('float32')).unsqueeze(1).to(dev)
    #print(edges.shape)
    global_features = torch.cat((global_features, torch.tensor(source.shape[0]).unsqueeze(0).to(dev)))
    
    graph_datapoint = Data(x=nodes, edge_index=adjacency_list, edge_attr=edges,y=global_features)
    return graph_datapoint
      
    
def create_graph_tensor(input_values, input_raw_values, input_json, mean, stdev, dev):
    ''' Turn the data into the form of a GraphTensor to allow for GNN use ''' 

    input_values_2 = np.asarray(input_values[2:]).astype('float32') # for resource and latency

    # parse model string into distinct nodes and edges
    nodes_count, source, target, raw_nodes_count = parse_json_string(input_json, (mean[0]+mean[1])/2, (stdev[0]+stdev[1])/2)

    # concatenate and transpose the adjacency list
    adjacency_list = torch.einsum('ij -> ji', torch.cat((torch.tensor(source).unsqueeze(1), torch.tensor(target).unsqueeze(1)), dim = 1)).to(dev)

    bops_features = np.empty(nodes_count.shape)

    for i in range(nodes_count.shape[0]):
        curr_nodes = raw_nodes_count[i]
        if i+1 == nodes_count.shape[0]:
            next_nodes = 1
        else:
            next_nodes = raw_nodes_count[i+1]
        
        p = input_raw_values[3]
        
        bops = curr_nodes * next_nodes * ( p**2 + 2 * p + math.log2(curr_nodes) )

        # arrange these to the same or similar order of magnitude as other values
        bops = math.sqrt(bops)/1000
    
        bops_features[i] = bops

    bops_features = bops_features.astype('float32')

    # node features are number of nodes in layer, and BOPs estimated
    nodes = torch.cat((torch.tensor(nodes_count).unsqueeze(1).to(dev), torch.tensor(bops_features).unsqueeze(1).to(dev)), dim=1)

    # edge vector at present is all ones, no training occurs on it besides implicit adjacency list
    edges = torch.tensor(np.ones((nodes_count.shape[0]-1),).astype('float32')).unsqueeze(1).to(dev)
    global_features = torch.tensor(input_values_2).to(dev)

    # add the number of edges itself as a global feature    
    global_features = torch.cat((global_features, torch.tensor(source.shape[0]).unsqueeze(0).to(dev)))
    graph_datapoint = Data(x=nodes, edge_index=adjacency_list, edge_attr=edges, y = global_features)

    return graph_datapoint   


def preprocess_data(model_folder, is_graph = False, input_folder="../results/results_combined.csv", input_folder1="../results/results_combined.csv",needs_json_parsing = False, is_already_serialized = False, mean = None, stdev = None, doing_train_test_split = True, dev = "cpu"):
    ''' Preprocess the data '''

    input_features = ["model_number", 'h_in','w_in','c_in','h_out','w_out','c_out','has_activation','TargetClockPeriod_hls','has_everything',"prec_total","prec_int","rf",'filters','Kernel_W','kernel_H', 'strides','padding',"latency",'resource', 'layer_type',"Relu","Softmax","Tanh","Sigmoid",'I/O_type','table_precision_total','table_precision_int','result_auto','table_size','result_total_precision','result_integer_precision','BatchNorm','xczu9egffvb11562e','xc7z020clg4001','xcu200fsgd21042e','xcu250figd21042Le','Resource_Units','Computational_Intensity']
    output_features = ["WorstLatency_hls", 'IntervalMax_hls',"FF_hls", "LUT_hls", "BRAM_18K_hls", "DSP_hls"]
    binary_feature_names = ['result_auto','has_everything','has_activation',"Relu","Softmax","Tanh","Sigmoid",'BatchNorm','latency','resource','xczu9egffvb11562e','xc7z020clg4001','xcu200fsgd21042e','xcu250figd21042Le']
    numeric_feature_names = [ 'model_number',"prec_total",'h_in','w_in','c_in','h_out','w_out','c_out' "prec_int", "rf",'filters','result_total_precision','result_integer_precision', "WorstLatency_hls", "IntervalMax_hls", "FF_hls", "LUT_hls",'Kernel_W','kernel_H', 'strides','table_precision_total','table_precision_int',"rf_times_precision",'table_size',
                             "BRAM_18K_hls", "DSP_hls",'TargetClockPeriod_hls','Resource_Units','Computational_Intensity']
    categorical_feature_names = ['padding', 'layer_type','I/O_type']
    special_feature_names = ["d_in","d_out"]

    #if needs_json_parsing:
     #   parse_file(input_folder)
      #  input_folder = 'auto_parsed_json.csv'
    
    _X, y, X_raw = preprocess_data_from_csv(model_folder, input_folder, input_folder1,input_features, output_features,
                             binary_feature_names, numeric_feature_names,
                             categorical_feature_names, special_feature_names, presaved_mean=mean, presaved_stdev=stdev)
   # print(len(_X[0][0]))
   # print(_X[0])
    print('x',len(_X))
    print('y',len(y))
    
    
    
    #load in the preprocessed mean and stdev values
    mean = np.load(model_folder + "/mean.npy")
    stdev = np.load(model_folder + "/stdev.npy")
    Masks=[]
    print('here',len(_X[0][0]))
    if (is_graph and not is_already_serialized):
        i = 0
        graph_tensor_list = []

        for i in range(len(_X)):


            # tensorize this data into the torch graph-based data format
              graph_tensor=create_graph_tensor1(_X[i], X_raw[i], mean, stdev, dev)
              if i==0:
                  print('global shape is',graph_tensor.x.shape)
              graph_tensor_list.append(graph_tensor)
        print('graph',len(graph_tensor_list))
          #  i += 1
           # if i % 5000 == 0:
            #    print("Processing special feature " + str(i))

        X = graph_tensor_list
    else:
        Tokens=[]
        
        for list in _X:
            mask=[]
            if(len(list)<51):
                i=len(list)
                mask=[0]*len(list) + [1]*(51-len(list))
                feature_len=len(list[0])
                padded_vector=np.zeros(shape=feature_len)
                #print('here')
                while i<51:
                    list.append(padded_vector)
                    i+=1
            Tokens.append(list)
            Masks.append(mask)
        Tokens=np.array(Tokens)
        print('Tokens',np.shape(Tokens))
        X=torch.tensor(Tokens).to(dev)
        Masks=torch.tensor(Masks).to(dev)
        print(X.shape, y.shape)

    #Split the data 70 - 20 - 10 train test val
    # Train and test
    #print("X Data: ",input_features)
    #print("Y Data: ",output_features)

    if doing_train_test_split:
        X_train, X_test, y_train, y_test, X_raw_train, X_raw_test = sklearn.model_selection.train_test_split(X, y, X_raw,  test_size=0.2, random_state=42, shuffle=True)
    else:
        # in this case, the user is responsible for the splitting
        X_train = X
        X_test = X
        y_train = y
        y_test = y
        X_raw_train = X_raw
        X_raw_test = X_raw
    if is_graph==False:
        return X_train,X_test,y_train,y_test,X_raw_train,X_raw_test,Masks
    return X_train,X_test,y_train,y_test,X_raw_train,X_raw_test






#X_train, X_test, y_train, y_test, X_raw_train, X_raw_test=preprocess_data(model_folder='C:/Users/LENOVO/Desktop/wa-hls4ml-main',is_graph=True,input_folder='auto_parsed_json.csv')
#print(X_train)
#mean1 = np.load('C:/Users/LENOVO/Desktop/wa-hls4ml-main/all-1' + "/mean.npy")
#stdev1 = np.load('C:/Users/LENOVO/Desktop/wa-hls4ml-main/all-1' + "/stdev.npy")
#X_train,X_test,y_train,y_test,X_raw_train,X_raw_test=preprocess_data(model_folder='C:/Users/LENOVO/Desktop/wa-hls4ml-main/all-ablation-parallelops',is_graph=True,input_folder='auto_parsed_json_alltrain_layers_config.csv',input_folder1='auto_parsed_json_alltrain_models.csv',doing_train_test_split=False)
#print(len(X_train[0].x[0]))
#print((X_test[0]))
#print(Masks.shape)