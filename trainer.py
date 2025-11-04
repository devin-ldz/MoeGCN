import os
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid
import os
import random
import numpy as np
import torch

class Trainer(object):
    def __init__(self, model, dataset, args):
        self.model = model.to(args.device)
        self.dataset = dataset
        self.device = args.device
        self.epochs = args.epochs
        self.lr = args.lr
        self.early_stop = args.early_stop
        self.optimizer = self.get_optimizer(self.model)
        self.best_acc = 0

        # 记录最优结果
        self.best_acc = 0
        self.best_gate = None
        self.early_stop_loss = float('inf')
        self.early_stopping_patience = 0


    def get_optimizer(self, model):
        optimizer = torch.optim.Adam(model.parameters(), lr=self.lr, weight_decay=5e-4)
        return optimizer

    def train(self):
        self.model.train()  # 设置模型为训练模式
        self.optimizer.zero_grad()  # 清空梯度
        y_partial = self.dataset.y.clone()
        y_partial[~self.dataset.train_mask] = -1  # 未标记节点设为 -1，表示未知
        out =  self.model(self.dataset.x, self.dataset.edge_index,y_partial) 
        loss = F.nll_loss(out[self.dataset.train_mask], self.dataset.y[self.dataset.train_mask])
        loss.backward()  # 反向传播
        self.optimizer.step()  # 更新参数
        return loss


    def test(self):
        self.model.eval()  # 设置模型为评估模式
        with torch.no_grad():
            y_partial = self.dataset.y.clone()
            y_partial[~self.dataset.train_mask] = -1
            out = self.model(self.dataset.x, self.dataset.edge_index,y_partial)
            pred = out.argmax(dim=1)  
            correct = pred[self.dataset.test_mask] == self.dataset.y[self.dataset.test_mask]
            accuracy = int(correct.sum()) / int(self.dataset.test_mask.sum())
        return accuracy


    def train_model(self):
        for epoch in range(1, self.epochs + 1):
            loss = self.train()

            if loss < self.early_stop_loss:
                self.early_stop_loss = loss
                self.early_stopping_patience = 0
            else:
                self.early_stopping_patience += 1

            if self.early_stopping_patience > self.early_stop:
                print("Early stopping")
                break
            acc = self.test()
            if acc > self.best_acc:
                self.best_acc = acc    
            if epoch % 10 == 0:  
                #print(self.model.prior)
                print(f"Epoch: {epoch:03d}, Loss: {loss:.4f}, Test Acc: {acc:.4f}")
        print(f"Best Test Acc: {self.best_acc:.4f}")
        print(self.best_gate)
