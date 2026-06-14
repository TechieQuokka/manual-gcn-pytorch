import torch.nn as nn
import torch.nn.functional as F
from .layers import GCNLayer

class GCN(nn.Module):
    """
    2-layer GCN Model
    """
    def __init__(self, nfeat, nhid, nclass, dropout):
        super(GCN, self).__init__()

        self.gc1 = GCNLayer(nfeat, nhid)
        self.gc2 = GCNLayer(nhid, nclass)
        self.dropout = dropout

    def forward(self, x, adj, return_embed=False):
        # Layer 1: GCN -> ReLU -> Dropout
        x = F.relu(self.gc1(x, adj))
        x = F.dropout(x, self.dropout, training=self.training)
        
        # Option to return embeddings for visualization/downstream tasks
        if return_embed:
            return x
            
        # Layer 2: GCN -> Log Softmax (for classification)
        x = self.gc2(x, adj)
        
        return F.log_softmax(x, dim=1)
