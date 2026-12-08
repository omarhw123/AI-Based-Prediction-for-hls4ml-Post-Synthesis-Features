import torch
from torch import nn

import numpy as np

from torch_geometric import nn as gnn
from torch_geometric.utils import add_self_loops, degree

import collections
import os
import sys
import math

def load_model(model_dir):
    # 1) Load the architecture (the full model object)
    model = torch.load(
        model_dir + "/model.pth",
        map_location=torch.device("cpu"),
        weights_only=False
    )

    # 2) Load the trained weights
    state_dict = torch.load(
        model_dir + "/model_weights.pth",
        map_location=torch.device("cpu")
    )
    model.load_state_dict(state_dict)

    # 3) Move to CPU and set to eval mode
    model.to("cpu")
    model.eval()

    return model



def save_model(model, model_dir):

    if not os.path.exists(model_dir):
        os.makedirs(model_dir)

    model.eval()
    torch.save(model, model_dir+"/model.pth")
    torch.save(model.state_dict(), model_dir+"/model_weights.pth")


class ClassificationNet(nn.Module):
    def __init__(self):
        super().__init__()

        modules = collections.OrderedDict()

        modules['fc1'] = nn.Linear(in_features=7, out_features=128)
        modules['elu1'] = nn.ELU()
        modules['fc2'] = nn.Linear(in_features=128, out_features=2048)
        modules['relu1'] = nn.LeakyReLU()
        modules['dropout1'] = nn.Dropout(0.4)
        modules['fc3'] = nn.Linear(in_features=2048, out_features=4096)
        modules['relu2'] = nn.LeakyReLU()
        modules['dropout2'] = nn.Dropout(0.6)
        modules['fc4'] = nn.Linear(in_features=4096, out_features=2048)
        modules['relu3'] = nn.LeakyReLU()
        modules['dropout3'] = nn.Dropout(0.4)
        modules['fc5'] = nn.Linear(in_features=2048, out_features=128)
        modules['elu2'] = nn.ELU()
        modules['dropout4'] = nn.Dropout(0.2)
        modules['output'] = nn.Linear(in_features=128, out_features=1)
        modules['sigmoid'] = nn.Sigmoid()

        self.layers = nn.Sequential(modules)


    def forward(self, x):
        '''Forward pass'''
        return self.layers(x)

    def switch_device(self, dev):
        return

def create_model_classification(dev):

    model = ClassificationNet().to(dev)
    return model

class RegressionNet(nn.Module):
    def __init__(self):
        super().__init__()

        modules = collections.OrderedDict()
        modules['fc1'] =  nn.Linear(in_features=7, out_features=128)
        modules['elu1'] =  nn.ELU()
        modules['fc2'] =  nn.Linear(in_features=128, out_features=2048)
        modules['relu1'] =  nn.LeakyReLU()
        modules['dropout1'] =  nn.Dropout(0.2)
        modules['fc3'] =  nn.Linear(in_features=2048, out_features=2048)
        modules['relu2'] =  nn.LeakyReLU()
        modules['dropout2'] =  nn.Dropout(0.3)
        modules['fc4'] =  nn.Linear(in_features=2048, out_features=2048)
        modules['relu3'] =  nn.LeakyReLU()
        modules['dropout3'] =  nn.Dropout(0.2)
        modules['fc5'] =  nn.Linear(in_features=2048, out_features=128)
        modules['elu2'] =  nn.ELU()
        modules['output'] =  nn.Linear(in_features=128, out_features=1)  

        self.layers = nn.Sequential(modules)

        def init_weights(m):
            if isinstance(m, nn.Linear):
                torch.nn.init.xavier_uniform_(m.weight)
                m.bias.data.fill_(0.0)

        self.layers.apply(init_weights)

    def forward(self, x):
        '''Forward pass'''
        return self.layers(x)

    def switch_device(self, x):
        return
    

def create_model_regression_single_feature(dev):
    model = RegressionNet().to(dev)
    return model

import torch
import torch.nn.functional as F
from torch.nn import LayerNorm, ELU, Dropout, Linear
from torch_geometric.nn import GATv2Conv

class GATv2ResidualBlock(torch.nn.Module):
    def __init__(self, in_channels, out_channels, heads=5, dropout=0.1):
        super().__init__()
        # Dynamic GATv2 layer
        self.conv = GATv2Conv(in_channels, out_channels, heads=heads, concat=True)
        
        # Output channels after concatenation: heads * out_channels
        self.total_out = heads * out_channels
        self.norm = LayerNorm(self.total_out)
        self.dropout = Dropout(dropout)
        self.elu = ELU()

        # Shortcut projection if dimensions don't match
        self.shortcut = Linear(in_channels, self.total_out) if in_channels != self.total_out else torch.nn.Identity()

    def forward(self, x, edge_index):
        # 1. Save identity for residual
        identity = self.shortcut(x)
        
        # 2. GATv2 Convolution
        out = self.conv(x, edge_index)
        
        # 3. Layer Normalization
        out = self.norm(out)
        
        # 4. ELU Activation
        out = self.elu(out)
        
        # 5. Dropout Regularization
        out = self.dropout(out)
        
        # 6. Residual Connection (Addition)
        return out + identity

class GraphNet(nn.Module):
    def __init__(self, num_global_features = 2, node_features=43,classification = True, dev = "cpu"):
        super().__init__()
        self.gat1 = GATv2Conv(in_channels=node_features, out_channels=512, heads=5,add_self_loops=False ,concat=True)
        # Output channels after concatenation: heads * out_channels
        self.total_out = 5 * 512
        self.global_features=num_global_features
        self.gat2 = GATv2Conv(in_channels=self.total_out, out_channels=512, heads=5,add_self_loops=False ,concat=True,edge_dim=5)
        self.norm = LayerNorm(self.total_out)
        self.dropout = Dropout(0.2)
        self.elu = ELU()
        self.res_proj1 = (
            nn.Linear(node_features, self.total_out)
            if node_features != self.total_out
            else nn.Identity()
        )
        self.final_node_proj = nn.Linear(
    in_features=self.total_out,
    out_features=512
)       
        self.pooling_nodes = gnn.MultiAggregation(aggrs=[gnn.SumAggregation(),gnn.MeanAggregation(),gnn.MaxAggregation()], mode='proj', mode_kwargs={"in_channels":512, "out_channels":512})
        mlp=collections.OrderedDict()
        mlp['fc1']=nn.Linear(in_features=(512+num_global_features), out_features=512)
        mlp['ln1']=LayerNorm(512)
        mlp['act1']=ELU()
        mlp['fc2']=nn.Linear(in_features=(512), out_features=256)
        mlp['ln2']=LayerNorm(256)
        mlp['act2']=ELU()
        mlp['fc3']=nn.Linear(in_features=(256), out_features=6)
        self.mlp1=nn.Sequential(mlp)
        def init_weights(m):
            if isinstance(m, nn.Linear):
                torch.nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                 nn.init.zeros_(m.bias)
        self.mlp1.apply(init_weights)
        self.final_node_proj.apply(init_weights)
        self.res_proj1.apply(init_weights)
          

    def preprocessing_layer(self, x, edge_index, edge_attr, y, batch_vector):
        ''' Perform a pre-convolution processing pass on the data, adding self-loops and passing features through individual neural nets '''

        # add self-loops to every graph to allow self-propogation
        edge_index, edge_attr = add_self_loops(edge_index, edge_attr=edge_attr, num_nodes=x.size(0), fill_value="add")
        
        # we would really like our global features to not be in one big list, let's reshape them
        num_total_glob_features = y.shape[0]
        batch_size = int(num_total_glob_features / self.global_features)
        y = torch.reshape(y, (batch_size, self.global_features))

        extra_features = y[batch_vector]

        #x = torch.cat((x, extra_features), dim=1)

        # the last of our global features is the number of edges in each graph. We should store that for later
        #y = y[:, :-1]

        # perform initial MLPs to get representations of our input features
        #x = self.preprocessing_node_nn(x)
        #edge_attr = self.preprocessing_edge_nn(edge_attr)
        # y = self.preprocessing_glob_nn(y)

        return x, edge_index, edge_attr, y


    def message_passing_layer(self, x, edge_index, edge_attr, batch_vector):
        ''' Perform the actual meat of the GNN, a Graph Attention layer followed by a Graph Convolution layer (which incorporates attention as a feature) '''

        # Graph attention network 1
        out, edge_tuple = self.gat1(x=x, edge_index=edge_index, return_attention_weights=True)
        edge_index, edge_attention = edge_tuple
        out=self.norm(out)
        out=self.elu(out)
        out=self.dropout(out)
        x=self.res_proj1(x)
        out=out+x
        # Message passing layer 1
        #out = self.middle_message_layer(x=out, edge_index=edge_index)
        #out = self.middle_message_activation(out)

        # Graph attention network 2
        for i in range(4):
         out1=out
         out, edge_tuple = self.gat2(x=out, edge_index=edge_index, edge_attr=edge_attention, return_attention_weights=True)
         edge_index, edge_attention = edge_tuple
         out=self.norm(out)
         out=self.elu(out)
         out=self.dropout(out)
         out=out+out1
        


        # Message passing layer 2
        

        return out


    def pooling_layer(self, x, edge_index, edge_attr, y, batch_vector):
        ''' Perform pooling of the data, combining features for all nodes/all edges into a single respective feature, and then putting the combined lump through a neural net to produce final output '''
        
        # pool the nodes
        out=self.final_node_proj(x)
        out=self.pooling_nodes(out,batch_vector)
        #print('out shape is',out.shape)
        #print('y shape is',y.shape) 
        out=torch.cat((out, y), dim=1)
        out=self.mlp1(out)
        
        

        return out

    def forward(self, graph):
        '''Forward pass'''

        x = graph.x
        edge_index = graph.edge_index
        edge_attr = graph.edge_attr
        y = graph.y
        batch_vector = graph.batch

        x, edge_index, edge_attr, y = self.preprocessing_layer(x, edge_index, edge_attr, y, batch_vector)
        x = self.message_passing_layer(x, edge_index, edge_attr, batch_vector)
        out = self.pooling_layer(x, edge_index, edge_attr, y, batch_vector)

        return out

    def switch_device(self, dev):
        self.dev = dev

def create_model_gnn_class(dev = "cuda"):
    model = GraphNet(num_global_features=4, classification=True, dev = dev).to(dev)
    return model

def create_model_gnn_reg(dev = "cuda"):
    model = GraphNet(num_global_features=8, node_features=36,classification=False, dev = dev).to(dev)
    return model
model=create_model_gnn_class()
print('model created successfully')
#save_model(model,model_dir='C:/Users/LENOVO/Desktop/wa-hls4ml-main/model')
