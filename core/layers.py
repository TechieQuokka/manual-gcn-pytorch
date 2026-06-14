import torch
import torch.nn as nn
from torch.nn.parameter import Parameter

class GCNLayer(nn.Module):
    """
    Graph Convolutional Layer (Kipf & Welling)
    Equation: H = activation(A_hat * H_prev * W)
    """
    def __init__(self, in_features, out_features, bias=True):
        super(GCNLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        # Trainable weight matrix W
        self.weight = Parameter(torch.FloatTensor(in_features, out_features))
        if bias:
            self.bias = Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter('bias', None)
        
        self.reset_parameters()

    def reset_parameters(self):
        # Xavier initialization
        nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x, adj):
        """
        x: Node features (N, in_features)
        adj: Normalized adjacency matrix (N, N) - Sparse or Dense
        """
        # 1. Feature transformation: X * W
        support = torch.mm(x, self.weight)
        
        # 2. Neighborhood aggregation: A_hat * (XW)
        # Using spmm for efficiency with sparse adjacency matrices
        output = torch.spmm(adj, support)
        
        if self.bias is not None:
            return output + self.bias
        else:
            return output

    def __repr__(self):
        return f"{self.__class__.__name__}({self.in_features} -> {self.out_features})"
