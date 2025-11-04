import os
import numpy as np
from tqdm import tqdm
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from MoeGCNConv import MoeGCNConv
from MoeGCN import MoeGCN
from trainer import Trainer
from torch_geometric.datasets import Planetoid
import os
import random
import numpy as np
import torch
import argparse
from utils import random_split_dataset



seed = 42
np.random.seed(seed)
random.seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False  # True can improve train speed
    torch.backends.cudnn.deterministic = True  # Guarantee that the convolution algorithm returned each time will be deterministic
torch.manual_seed(seed)
os.environ['PYTHONHASHSEED'] = str(seed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser('Set args', add_help=False)
    parser.add_argument('--lr', type=float, default=0.001, help='')
    parser.add_argument('--data_name', type=str, default='cora', help='')
    parser.add_argument('--num_experts', type=int, default=1,help='')
    parser.add_argument('--epochs', type=int, default=1000, help='')
    parser.add_argument('--early_stop', type=str, default=100, help='')
    parser.add_argument('--device', type=str, default='cuda:0', help='')
    args = parser.parse_args()
    if args.data_name == 'cora':
        dataset = Planetoid(root='/home/dongzhi/GCN_Test/data/cora', name='Cora')
        data = dataset[0].to(args.device)
        #data = random_split_dataset(data, train_ratio=0.6, val_ratio=0.2, seed=seed)
        in_channels = dataset.num_node_features
        hidden_channels = 128
        num_nodes = data.num_nodes
        out_channels = dataset.num_classes
        dropout_p = 0.5
        alpha=0.3
        beta=1
        gamma=0.1
        num_share=1
        ablation=False

    elif args.data_name == 'citeseer':
        dataset = Planetoid(root='/home/dongzhi/GCN_Test/data/citeseer', name='CiteSeer')
        data = dataset[0].to(args.device)
        data = random_split_dataset(data, train_ratio=0.6, val_ratio=0.2, seed=seed)
        in_channels = dataset.num_node_features
        hidden_channels = 128
        num_nodes = data.num_nodes
        out_channels = dataset.num_classes
        dropout_p = 0.5
        alpha=0.01
        beta=1
        gamma=0.02
        num_share=1
        ablation=False

    elif args.data_name == 'pubmed':
        dataset = Planetoid(root='/home/dongzhi/GCN_Test/data/pubmed', name='PubMed')
        data = dataset[0].to(args.device)
        data = random_split_dataset(data, train_ratio=0.6, val_ratio=0.2, seed=seed)
        in_channels = dataset.num_node_features
        hidden_channels = 128
        num_nodes = data.num_nodes
        out_channels = dataset.num_classes
        dropout_p = 0.5
        alpha=0.2
        beta=0.8
        gamma=1
        num_share=1
        ablation=True
    else:
        raise Exception('data_name cannot be None')

model = MoeGCNConv(in_channels=in_channels,
            hidden_channels=hidden_channels,
            out_channels=out_channels,
            num_experts=args.num_experts,
            num_nodes = num_nodes,
            dropout_p=dropout_p,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            num_share=1,
            ablation=ablation,
            device=args.device).to(args.device)

'''
model = MoeGCN(in_channels=in_channels,
            hidden_channels=hidden_channels,
            out_channels=out_channels,
            num_experts=args.num_experts,
            num_layers=2,
            num_nodes = num_nodes,
            dropout_p=dropout_p,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            num_share=num_share,
            ablation=ablation,
            device=args.device).to(args.device)

'''
Trainer = Trainer(model=model,
                  dataset=data,
                  args=args)
Trainer.train_model()
'''
from utils import random_split_dataset

acc_list = []
for split_id in range(10):
    print(f"\n=== Running random split {split_id+1}/10 ===")
    data = random_split_dataset(data, seed=seed + split_id)
    model = MoeGCN(in_channels=in_channels,
            hidden_channels=hidden_channels,
            out_channels=out_channels,
            num_experts=args.num_experts,
            num_layers=2,
            num_nodes = num_nodes,
            dropout_p=dropout_p,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            num_share=num_share,
            ablation=ablation,
            device=args.device).to(args.device)
    trainer = Trainer(model=model, dataset=data, args=args) 
    trainer.train_model()
    acc_list.append(trainer.best_acc)

print(f"\nAverage Acc over 10 splits: {np.mean(acc_list):.4f} ± {np.std(acc_list):.4f}")
'''