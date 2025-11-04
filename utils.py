import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import degree, to_undirected
from torch_geometric.nn import GCNConv
import torch
import numpy as np
from torch_geometric.utils import index_to_mask
from torch_geometric.utils import add_remaining_self_loops, degree

# ============================================================
# 工具函数：邻接表（无向、无自环），精确局部导通率 φ_i
# ============================================================

def build_adj_lists(edge_index, num_nodes):
    """
    把无向边转为 Python 的邻接表（list[set]），用于精确计算 |E(N(i))|。
    不添加自环；保持无向、去重。
    """
    ei = to_undirected(edge_index, num_nodes=num_nodes)
    rows, cols = ei[0].tolist(), ei[1].tolist()
    adj = [set() for _ in range(num_nodes)]
    for u, v in zip(rows, cols):
        if u == v:
            continue
        adj[u].add(v)
        adj[v].add(u)
    return adj

@torch.no_grad()
def exact_local_conductance_phi(edge_index, num_nodes):
    """
    精确版局部导通率（B1方案，对应文中 φ_i）：
      S_i = {i} ∪ N(i)
      vol(S_i)  = sum_{v∈S_i} d_v
      E_in(S_i) = d_i + |E(N(i))|   # i-邻边 + 邻居诱导子图内部边
      cut(S_i,~S_i) = vol(S_i) - 2*E_in(S_i)
      φ_i = cut / vol(S_i) ∈ [0,1]；若 vol=0（孤立点），设 φ_i = 1（最易泄露/最不稳定）
    复杂度：∑ O(d_i^2) 用邻接表交集精确计数 |E(N(i))|
    """
    adj = build_adj_lists(edge_index, num_nodes)
    deg = torch.tensor([len(adj[i]) for i in range(num_nodes)], dtype=torch.float32)

    phi = torch.zeros(num_nodes, dtype=torch.float32)
    for i in range(num_nodes):
        Ni = adj[i]
        di = len(Ni)
        if di == 0:
            phi[i] = 1  # 孤立点：视为“导通极高”（最不稳定）
            continue

        # 计算 |E(N(i))|：对每个 j∈N(i)，数 N(j) 与 N(i) 的交集大小，最后 /2 去重
        internal_edges_twice = 0
        for j in Ni:
            internal_edges_twice += len(adj[j].intersection(Ni))
        E_Ni = internal_edges_twice // 2  # 无向边计一次

        # vol(S_i) = sum_{v∈{i}∪N(i)} d_v
        vol_Si = di + sum(len(adj[v]) for v in Ni)
        E_in_Si = di + E_Ni
        cut_Si = vol_Si - 2 * E_in_Si

        if vol_Si <= 0:
            phi[i] = 1.0
        else:
            # 数值稳定：裁剪到 [0,1]
            phi[i] = float(max(0.0, min(1.0, cut_Si / vol_Si)))

    return phi, deg


def robust_sigmoid_normalize(z, eps=1e-8):
    """
    把 z 使用 median/MAD 鲁棒归一（z-score）后过 Sigmoid：
      τ_i = σ( (z_i - median)/ (1.4826 * MAD + eps) )
    对应文中 “Normalize → z-score→sigmoid”
    """
    z = z.float()
    med = z.median()
    mad = (z - med).abs().median()
    scale = 1.4826 * mad + eps
    tau = torch.sigmoid((z - med) / scale)
    return tau

def f_deg_sqrt_norm(deg):
    """
    度敏感项（对应文中 A）：f_deg(i) = sqrt(d_i+1) 经 min-max 归一
    也可改为 log(d_i+1)；这里使用与对称归一化极限一致的 sqrt 版本。
    """
    f = torch.sqrt(deg + 1.0)
    minv, maxv = float(f.min()), float(f.max())
    if maxv - minv < 1e-12:
        return torch.zeros_like(f)
    return (f - minv) / (maxv - minv)

def f_homo_neighbor(x, edge_index, y=None, rbf_sigma=None, eps=1e-8):
    """
    同质性项（对应文中 C）：
      - 有标签：同类邻居占比
      - 无标签：邻居特征的 RBF 相似度均值
    返回 f_homo ∈ [0,1]
    """
    num_nodes = x.size(0)
    ei = to_undirected(edge_index, num_nodes=num_nodes)
    rows, cols = ei[0], ei[1]

    if y is not None:
        # 有标签：统计同类邻居占比
        same = (y[rows] == y[cols]).float()
        degs = degree(rows, num_nodes=num_nodes).clamp(min=1.0)
        homo_sum = torch.zeros(num_nodes, dtype=torch.float32, device=x.device)
        homo_sum.index_add_(0, rows, same)
        f_homo = (homo_sum / degs).float()
        return f_homo

    # 无标签：RBF 相似度（仅沿边计算，近似局部同质性）
    # 估计 sigma：用边上的局部距离的中位数
    with torch.no_grad():
        diffs = x[rows] - x[cols]
        d2 = (diffs * diffs).sum(dim=1)  # 边的平方距离
        if rbf_sigma is None:
            # sigma^2 = median(d^2) / log(2)：使得中位距离的相似度≈0.5
            med = d2.median()
            sigma2 = med / (torch.log(torch.tensor(2.0, device=x.device)) + 1e-8) + 1e-8
        else:
            sigma2 = torch.tensor(rbf_sigma**2, device=x.device)

        s_ij = torch.exp(-d2 / (sigma2 + eps))  # RBF 相似度 ∈ (0,1]
        degs = degree(rows, num_nodes=num_nodes).clamp(min=1.0)
        s_sum = torch.zeros(num_nodes, dtype=torch.float32, device=x.device)
        s_sum.index_add_(0, rows, s_ij.float())
        f_homo = (s_sum / degs).float()
        return f_homo


def compute_prior_scores(x, edge_index, L_max, alpha, beta, gamma, num_share,y=None,):
    """
    先验分数 τ_i 与预算 B_i^{prior}（与文中公式严格对应）：
      z_i = α f_deg(i) + β f_lcr(i) - γ f_homo(i)
      τ_i = Normalize(z_i)  # robust sigmoid
      B_i^{prior} = floor( 1 + (L_max - 1) * (1 - τ_i) )
    其中 f_lcr = φ_i 为精确“局部导通率”。
    """
    device = x.device
    num_nodes = x.size(0)
    alpha = float(alpha)
    beta = float(beta)
    gamma = float(gamma)

    # f_lcr: 精确 φ_i + 度
    phi, deg_cpu = exact_local_conductance_phi(edge_index.cpu(), num_nodes)
    phi = phi.to(device)
    deg = deg_cpu.to(device)

    # f_deg: sqrt(d+1) → min-max
    f_deg = f_deg_sqrt_norm(deg)

    # f_homo: 有标签：同类邻比；无标签：RBF邻域相似度
    f_homo = f_homo_neighbor(x, edge_index, y=y)

    # 线性融合 z_i（正负号与权重对应文中定义）
    z = alpha * f_deg + beta * phi - gamma * f_homo
    # 鲁棒归一 → τ_i ∈ [0,1]
    tau = robust_sigmoid_normalize(z)
    B_prior = torch.floor(num_share + (L_max - num_share) * (1 - tau)).long().clamp(min=1, max=L_max)
    num_nodes = len(B_prior)
    M = torch.zeros((num_nodes, L_max), dtype=torch.long)
    for i in range(num_nodes):
        bi = int(B_prior[i].item())
        M[i, :bi] = 1
    '''
    prior_pack = {
        "tau": tau,           # 过平滑倾向（越大越易抹平）
        "B_prior": B_prior,   # 层深预算
        "f_deg": f_deg,
        "f_lcr_phi": phi,
        "f_homo": f_homo,
        "z": z,
    }
    '''
    return M.float()





def random_split_dataset(data, train_ratio=0.6, val_ratio=0.2, seed=42):
    """
    将 Planetoid 数据重新划分为随机 60/20/20，替代固定 Planetoid 划分。
    """
    np.random.seed(seed)
    num_nodes = data.num_nodes
    all_indices = np.arange(num_nodes)
    np.random.shuffle(all_indices)

    n_train = int(train_ratio * num_nodes)
    n_val = int(val_ratio * num_nodes)

    train_idx = all_indices[:n_train]
    val_idx = all_indices[n_train:n_train + n_val]
    test_idx = all_indices[n_train + n_val:]

    data.train_mask = index_to_mask(torch.tensor(train_idx), size=num_nodes)
    data.val_mask = index_to_mask(torch.tensor(val_idx), size=num_nodes)
    data.test_mask = index_to_mask(torch.tensor(test_idx), size=num_nodes)

    print(f"[Split Info] Train: {len(train_idx)}, Val: {len(val_idx)}, Test: {len(test_idx)}")
    return data




@torch.no_grad()
def normalize_adj(edge_index, num_nodes, device):
    """GCN-style 邻接矩阵归一化 D^{-1/2} A D^{-1/2}"""
    row, col = edge_index
    deg = degree(col, num_nodes=num_nodes, dtype=torch.float)
    deg_inv_sqrt = deg.pow(-0.5)
    deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0
    norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]
    return row, col, norm.to(device)

@torch.no_grad()
def propagate_once(edge_index, x):
    """执行一次归一化邻居聚合 A_hat X"""
    num_nodes = x.size(0)
    device = x.device
    row, col, norm = normalize_adj(edge_index, num_nodes, device)
    out = torch.zeros_like(x)
    out.index_add_(0, row, norm.unsqueeze(-1) * x[col])
    return out

@torch.no_grad()
def build_gating_features(x, edge_index):
    ax = propagate_once(edge_index, x)
    a2x = propagate_once(edge_index, ax)
    feat = torch.cat([x, (ax - x).abs(), (a2x - x).abs()], dim=1)
    return feat



class NodeWiseGate(nn.Module):
    def __init__(self, in_channels, num_experts, hidden_dim=64, dropout=0.0):
        super().__init__()

        self.mlp = nn.Sequential(
            nn.Linear(in_channels, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_experts)
        )

        self.reset_parameters()

    def reset_parameters(self):
        # 第一层：Xavier + bias=0
        nn.init.xavier_uniform_(self.mlp[0].weight)
        nn.init.zeros_(self.mlp[0].bias)
        bound = 1e-3
        nn.init.xavier_uniform_(self.mlp[3].weight)
        nn.init.zeros_(self.mlp[3].bias)


    def forward(self, x, edge_index):
        logits = self.mlp(x)   # [N, num_experts]
        return logits          # Softmax 在外面做
