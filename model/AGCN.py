import torch
import torch.nn.functional as F
import torch.nn as nn

def graph_matmul(adj, x):
    if adj.dim() == 2:
        return torch.einsum("nm,bmc->bnc", adj, x)
    return torch.einsum("bnm,bmc->bnc", adj, x)

class AVWGCN(nn.Module):
    def __init__(self, dim_in, dim_out, cheb_k, embed_dim):
        super(AVWGCN, self).__init__()
        self.cheb_k = cheb_k
        self.weights_pool = nn.Parameter(torch.FloatTensor(embed_dim, cheb_k, dim_in, dim_out))
        self.bias_pool = nn.Parameter(torch.FloatTensor(embed_dim, dim_out))
    def forward(self, x, node_embeddings, supports=None):
        #x shaped[B, N, C], node_embeddings shaped [N, D] -> supports shaped [N, N]
        #output shape [B, N, C]
        node_num = node_embeddings.shape[0]
        if supports is None:
            supports = F.softmax(
                F.relu(torch.mm(node_embeddings, node_embeddings.transpose(0, 1))), dim=1
            )
        if supports.dim() == 2:
            support_set = [torch.eye(node_num).to(supports.device), supports]
        else:
            batch_size = supports.shape[0]
            eye = torch.eye(node_num, device=supports.device).unsqueeze(0).expand(batch_size, -1, -1)
            support_set = [eye, supports]
        #default cheb_k = 3
        for k in range(2, self.cheb_k):
            if supports.dim() == 2:
                support_set.append(torch.matmul(2 * supports, support_set[-1]) - support_set[-2])
            else:
                support_set.append(2 * graph_matmul(supports, support_set[-1]) - support_set[-2])
        if supports.dim() == 2:
            supports = torch.stack(support_set, dim=0)
        else:
            supports = torch.stack(support_set, dim=1)
        weights = torch.einsum('nd,dkio->nkio', node_embeddings, self.weights_pool)  #N, cheb_k, dim_in, dim_out
        bias = torch.matmul(node_embeddings, self.bias_pool)                       #N, dim_out
        if supports.dim() == 3:
            x_g = torch.einsum("knm,bmc->bknc", supports, x)      #B, cheb_k, N, dim_in
        else:
            x_g = torch.einsum("bknm,bmc->bknc", supports, x)
        x_g = x_g.permute(0, 2, 1, 3)  # B, N, cheb_k, dim_in
        x_gconv = torch.einsum('bnki,nkio->bno', x_g, weights) + bias     #b, N, dim_out
        return x_gconv