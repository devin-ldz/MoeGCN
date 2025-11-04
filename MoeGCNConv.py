import os
import numpy as np
from tqdm import tqdm
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from GCN import GCNConv
#from torch_geometric.nn import GCNConv
import os
import random
import numpy as np
import torch
from utils import compute_prior_scores
from utils import NodeWiseGate

def silu(x):
    return x*F.sigmoid(x)

class MoeGCNConv(torch.nn.Module):
    def __init__(self, 
    in_channels, 
    hidden_channels, 
    out_channels,
    num_nodes,
    num_experts,
    dropout_p,
    alpha,
    beta,
    gamma,
    num_share,
    ablation,
    device):
        super().__init__()
        self.ablation = ablation
        if self.ablation == True:
            self.experts1 = GCNConv(in_channels, hidden_channels, num_experts,ablation=True) 
            self.experts2 = GCNConv(hidden_channels, out_channels, num_experts,ablation=True) 
        else:
            self.experts1 = nn.ModuleList([
            GCNConv(in_channels, hidden_channels, k=i+1) for i in range(num_experts)])
            self.experts2 = nn.ModuleList([
            GCNConv(hidden_channels, out_channels, k=i+1) for i in range(num_experts)])

        self.gate_weights1 = nn.Parameter(torch.ones(num_nodes,num_experts))
        self.gate_weights2 = nn.Parameter(torch.ones(num_nodes,num_experts))
        self.gate_mlp1 = NodeWiseGate(in_channels, num_experts, 64)
        self.gate_mlp2 = NodeWiseGate(hidden_channels, num_experts, 64)
        self.num_experts = num_experts
        self.num_nodes = num_nodes
        self.dropout_p=dropout_p
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.prior = None
        self.num_share = num_share
        self.device = device

        # 初始化参数
        self.reset_parameters()

    def reset_parameters(self):

        # 初始化专家权重，例如使用均匀分布
        #torch.nn.init.uniform_(self.gate_weights1)
        #torch.nn.init.uniform_(self.gate_weights2)    
        if self.ablation == True:    
            self.experts1.reset_parameters()
            self.experts2.reset_parameters()
        else:
            for expert in self.experts1:
                expert.reset_parameters()
            for expert in self.experts2:
                expert.reset_parameters()

        #self.final_linear.reset_parameters()

        

    
    def forward(self, x, edge_index,y=None):
        if(self.prior==None):
            self.prior = compute_prior_scores(
            x, edge_index, self.num_experts,self.alpha, self.beta, self.gamma, self.num_share,y
            )
            self.prior=self.prior.to(self.device)
            self.prior[self.prior == 0] = float("-inf")
        
        gate_weights1 = self.gate_mlp1(x, edge_index)
        mask = (self.prior > 0)  # bool 掩码
        gate_weights1 = gate_weights1.masked_fill(~mask, float('-inf'))
        gate_weights1 = F.softmax(gate_weights1, dim=1)
        gate_weights1 = gate_weights1.unsqueeze(-1)
        if self.ablation == True:
            experts_output1 = self.experts1(x,edge_index)
        else:  
            experts_output1 = [expert(x, edge_index) for expert in self.experts1]
            experts_output1 = torch.stack(experts_output1, dim=1)
        experts_output1 = silu(experts_output1)
        experts_output1= torch.sum(experts_output1*gate_weights1, dim=1)  
        #experts_output1= torch.sum(experts_weight1 * experts_output1, dim=1)    
        # 4. 经过 ReLU 激活函数和 Dropout
        #weighted_output = F.relu(weighted_output)
        experts_output1 = F.dropout(experts_output1, p=self.dropout_p, training=self.training)   
        #self.gate_weights2[self.prior == 0] = float("-inf")
        gate_weights2 = self.gate_mlp2(experts_output1, edge_index)
        gate_weights2 = gate_weights2.masked_fill(~mask, float('-inf'))
        gate_weights2 = F.softmax(gate_weights2, dim=1)
        gate_weights2 = gate_weights2.unsqueeze(-1)
        if self.ablation == True:
            experts_output2 = self.experts2(experts_output1,edge_index)
        else:
            experts_output2 = [expert(experts_output1, edge_index) for expert in self.experts2]
            experts_output2 = torch.stack(experts_output2, dim=1)
        experts_output2 = silu(experts_output2)
        experts_output2= torch.sum(experts_output2*gate_weights2, dim=1) 
        #experts_output2= torch.sum(experts_weight2 * experts_output2, dim=1)    
        # 4. 经过 ReLU 激活函数和 Dropout
        #weighted_output = F.relu(weighted_output)
        out = F.dropout(experts_output2, p=self.dropout_p, training=self.training)
    
        return F.log_softmax(out, dim=1)
