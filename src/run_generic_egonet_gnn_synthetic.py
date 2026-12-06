import argparse
import numpy as np
import torch
import torch.nn.functional as F
import pandas as pd
from timeit import default_timer as timer
from tqdm.auto import tqdm

import networkx as nx
import matplotlib.pyplot as plt
import time
import random
import os

from sklearn.model_selection import train_test_split
def set_seed(seed=1):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # torch.cuda.manual_seed_all(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False  
    # torch.backends.cudnn.enabled = False
    
torch.use_deterministic_algorithms(True, warn_only=True)

def seed_worker(worker_id):
    worker_seed = torch.initial_seed()%2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

from torch_geometric.data import Data
import torch_geometric.transforms as T
from torch_geometric.utils import subgraph, degree
import torch.distributions as distributions
from torch_sparse import SparseTensor
import torch_sparse
from torch.utils.data import Dataset
from torch_scatter import segment_csr
from torch_geometric.utils import scatter
from torcheval.metrics import R2Score
from ray import tune
from utils import wasserstein
from torch.utils.data import Subset
from torch_geometric.loader import DataLoader as GraphDataLoader


import yaml
from datetime import datetime

from torch_geometric.transforms import BaseTransform
from torch.utils.data import Dataset

from sklearn.model_selection import train_test_split
import flaml
from ray import tune
from torcheval.metrics import R2Score
from utils import wasserstein

os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
os.environ['RAY_PICKLE_VERBOSE_DEBUG']='0'
os.environ['TUNE_MAX_PENDING_TRIALS_PG']='8'
os.environ['RAY_DISABLE_MEMORY_MONITOR']='1'

def set_seed(seed=1):
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False  
    torch.backends.cudnn.enabled = False
    
from nscm import *
from network_skeleton import NetworkSkeleton, NSCMGenerator
from nscm_functions import FunctionsSetupSemiLinear

def warn(*args, **kwargs):
    pass
import warnings
warnings.warn = warn

def normalizeY(Y, ymean=None, ystd=None):
    if ymean is None:
        ymean = Y.mean()
    if ystd is None:
        ystd = Y.std()
    Y = (Y - ymean).div(ystd+1e-12)
    return Y

def denormalizeY(Y, ymean, ystd):
    return (Y*ystd) + ymean

def std_scaling(X):
    X = (X - X.mean(0,keepdim=True)).div(X.std(0,keepdim=True)+1e-12)
    return X


class StdScaling(BaseTransform):
    r"""Centers and normalizes node positions to the interval :math:`(-1, 1)`.
    """
    def __init__(self):
        pass

    def __call__(self, data):
        data.x = std_scaling(data.x)
        return data
    

class EgoDataset(Dataset):
    def __init__(self, nodes_df, edges_df, treatment='X', outcome='Y'):
        data = Data()
        features = sorted(set(nodes_df.columns) - set([treatment, outcome, f"{treatment}'", f'{outcome}_cf']))
        data.x = torch.FloatTensor(nodes_df[features].values)
        data.treatments = torch.FloatTensor(nodes_df[[treatment]].values)
        data.outcomes = torch.FloatTensor(nodes_df[[outcome]].values)
        data.edge_index = torch.LongTensor(np.stack(edges_df.index.values)).t().contiguous()
        data.edge_attr = torch.FloatTensor(edges_df.values.copy())
        data.num_nodes = data.x.size(0)
        transform = T.Compose([T.ToUndirected()])
        data = transform(data)
        deg = degree(data.edge_index[0], num_nodes=len(nodes_df))
        data.ptr = torch.cat([torch.tensor([0]), deg.cumsum(0)]).long()        
        self.adj_set = SparseTensor(row=data.edge_index[0], col=data.edge_index[1], sparse_sizes=(data.num_nodes, data.num_nodes))
        self.data = data
        
    def __len__(self):
        return self.data.num_nodes

    def __getitem__(self, ego_id):
        if isinstance(ego_id, torch.Tensor):
            ego_id = ego_id.item()
        neighbors = self.adj_set[ego_id].storage.col()
        edge_ind, edge_attr = subgraph(neighbors, edge_index=self.data.edge_index, edge_attr=self.data.edge_attr, relabel_nodes=True)
        ego_edges = self.data.edge_attr[self.data.ptr[ego_id]:self.data.ptr[ego_id+1]]
        ego_net = Data(ego_id=ego_id, edge_index=edge_ind, subset=neighbors, edge_attr=edge_attr, num_nodes=len(neighbors), ego_edges=ego_edges)
        return ego_net


class MLPLayer(torch.nn.Module):
    def __init__(self, indim, outdim, hdim=None, num_layers=1, dropout=0., batchnorm=False, bias=True):
        super(MLPLayer, self).__init__()
        self.num_layers = num_layers
        self.dropout = dropout
        if hdim is None:
            hdim = outdim
        self.emb = torch.nn.Linear(indim, hdim, bias=bias)
        self.mlp = torch.nn.ModuleList()
        self.bn = torch.nn.ModuleList()        
        for i in range(num_layers-1):
            if i == num_layers-2:
                self.mlp.append(torch.nn.Linear(hdim, outdim, bias=bias))
            else:
                self.mlp.append(torch.nn.Linear(hdim, hdim, bias=bias))
            if batchnorm:
                self.bn.append(torch.nn.BatchNorm1d(outdim))
            else:
                self.bn.append(torch.nn.Identity())
    
    def forward(self, x):
        emb = (self.emb(x))
        # if emb.size(1) == x.size(1):
        #     x = emb + x
        # else:
        x = emb
        for i in range(self.num_layers-1):
            x = F.dropout(x, self.dropout, self.training)
            x = torch.relu(self.bn[i](x))
            x = self.mlp[i](x)
            if emb.size(1) == x.size(1):
                x = emb + x
            emb = x
        x = F.dropout(x, self.dropout, self.training)
        return x
        

class EgoNetGNN(torch.nn.Module):
    def __init__(self, node_dim, node_hidden, edge_dim, edge_hidden=None,
                num_layers=1, dropout=0., bias=True, norm=False, outdim=3,
                f_hops=1, e_hops=1,
                local_structure_variant=False, enable_mask=True
                ):
        super(EgoNetGNN, self).__init__()
        assert num_layers >=1
        assert f_hops >= 1
        assert node_hidden >=2 and (edge_hidden is None or edge_hidden is not None and edge_hidden >=1)
        torch.manual_seed(9)
        
        self.local_structure_variant = local_structure_variant
        self.enable_mask = enable_mask
        self.e_hops = e_hops
        self.f_hops = f_hops
        self.norm = norm
        self.num_layers = num_layers
        self.dropout = dropout
        self.activation = torch.nn.ReLU()
        
        ego_hidden = node_hidden//2
        peer_hidden = node_hidden - ego_hidden
        if edge_hidden is None:
            edge_hidden = ego_hidden
        embed_dim = ego_hidden + peer_hidden + edge_hidden
        self.hdim_f = embed_dim
        self.hdim_e = 2*outdim
        # Feature Mapping
        self.peer_embs = torch.nn.ModuleList()
        self.peer_embs.append(MLPLayer(node_dim+edge_dim, peer_hidden+edge_hidden, num_layers=num_layers))
        for hop in range(1, f_hops):
            self.peer_embs.append(MLPLayer(peer_hidden+edge_hidden, peer_hidden+edge_hidden, num_layers=num_layers))
        self.ego_emb = MLPLayer(node_dim, ego_hidden, num_layers=num_layers, dropout=dropout)
        # Exposure Mapping
        if self.local_structure_variant:
            hdim = 2*(edge_dim) + 1
            self.expdim = 2*(edge_dim) + 1
        else:
            hdim = 2*(embed_dim + edge_dim) + 1
            self.expdim = node_hidden
            self.exp_embs0 = MLPLayer(2*self.hdim_f, self.hdim_f, num_layers=num_layers, dropout=dropout)
            self.exp_embs1 = MLPLayer(embed_dim + edge_dim + 1, embed_dim + edge_dim + 1, num_layers=num_layers, dropout=dropout)
        if self.enable_mask:
            self.W0 = torch.nn.Parameter(torch.empty(hdim, self.expdim))
            torch.nn.init.uniform_(self.W0, -0.1, 0.1)
            self.encoder = torch.nn.Linear(self.expdim, self.expdim)
            self.mask = torch.nn.Parameter(torch.empty_like(self.W0))
            torch.nn.init.uniform_(self.mask, -0.01, 0.01)
        else:
            self.encoder = MLPLayer(hdim, self.expdim, num_layers=num_layers, dropout=dropout)

        self.exp_embs2 = MLPLayer(self.expdim, outdim, hdim=self.expdim, 
                                  num_layers=num_layers, bias=False)
        # self.exp_embs2 = torch.nn.ModuleList([
        #         MLPLayer(self.expdim, self.expdim,# hdim=self.expdim, 
        #                           num_layers=num_layers, bias=False),
        #         torch.nn.Linear(self.expdim, outdim, bias=False)
        #         ])

        self.decoder0_t0 = torch.nn.Sequential(
            MLPLayer(2*outdim, 1, num_layers=1, dropout=dropout, bias=True),
        )
        self.decoder0_t1 = torch.nn.Sequential(
            MLPLayer(2*outdim, 1, num_layers=1, dropout=dropout, bias=True),
        )

    def embed(self, ego_net, device=None):
        if device is None:
            device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        row, col = ego_net.edge_index
        adj = SparseTensor(row=row, col=col, sparse_sizes=(ego_net.num_nodes, ego_net.num_nodes)).t().to(device)
        f_ego = ego_net.x.to(device)
        h_ego = self.ego_emb(f_ego)
        f_peer = torch.cat([f_ego[col], ego_net.edge_attr.to(device)], dim=1)
        # h_peer = self.activation(adj.matmul(self.peer_embs(f_peer)))
        h_peer = self.peer_embs[0](f_peer)
        h_peer = self.activation(segment_csr(h_peer, ego_net.ptr.to(device)))
        for hop in range(1, self.f_hops):
            h_peer = h_peer + self.activation(adj.matmul(self.peer_embs[hop](h_peer))) 
        h = torch.cat([h_ego, h_peer], dim=1)
        return h
    
    def forward(self, h, batch, t, int_t=None):
        row, col = batch.edge_index
        batch_adj = SparseTensor(row=row, col=col, sparse_sizes=(batch.num_nodes, batch.num_nodes)).t() 
        f_ego = h[batch.ego_id]
        f_ego_edge = batch.ego_edges
        f_peer = h[batch.subset]
        f_peer_edge = batch.edge_attr
        data = dict(f_ego=f_ego, f_peer=f_peer,
                    f_ego_edge=f_ego_edge.float(), f_peer_edge=f_peer_edge,
                    f_peer_t=t[batch.subset].to(batch.edge_index.device) if int_t is None else int_t
                   )
        exposuremap, prior, mask = self.exposuremap(batch_adj, batch, data)
        featuremap = h[batch.ego_id]
        return featuremap, exposuremap, prior, mask
    
    def exposuremap(self, adj, batch, data):
        t = data['f_peer_t']
        if self.local_structure_variant:
            h = torch.cat([data['f_ego_edge'], t], dim=1)
        else:
            f_ego = data['f_ego'][batch.batch]
            f_peer = data['f_peer']
            f = torch.relu(self.exp_embs0(torch.cat([f_peer, (f_ego-f_peer)**2], dim=1)))
            h = torch.cat([f, data['f_ego_edge'], t], dim=1)
        h_peer = adj.matmul(h)
        for hop in range(1, self.e_hops):
            h_peer = h_peer + torch.relu(adj.matmul(self.exp_embs1(h_peer)))
        # h_peer1 = adj.matmul(h_peer) #TODO Multi-hop aggregation within ego network
        h = torch.cat([h[:,:-1], h_peer], dim=1)
        if self.enable_mask:
            mask = self.mask.sigmoid()
            h = torch.relu(h.matmul(self.mask.sigmoid()*self.W0))
            exp = torch.relu(self.encoder(h))
        else:
            exp = torch.relu(self.encoder(h))
            mask = None
        exp = torch.log(exp+1)
        # out0 = torch.relu(self.exp_embs2[1](torch.relu(self.exp_embs2[0](exp))))
        out0 = torch.relu(self.exp_embs2(exp))
        out0_ego_t = segment_csr(out0*t, batch.ptr)
        out0_ego = segment_csr(out0, batch.ptr)
        out0 = out0_ego_t/(out0_ego+1e-8)
        out = torch.cat([out0, 1-torch.exp(-out0_ego_t)], dim=1)
        prior = segment_csr(t, batch.ptr, reduce='mean')
        return out, prior, mask
        
class TLearner(torch.nn.Module):
    def __init__(self, num_features, num_exposure, num_hidden=32, out_layers=1, dropout=0., num_layers=2, clip=0, use_cfr=True):
        super(TLearner, self).__init__()
        torch.manual_seed(9)
        self.hid = num_hidden
        self.out_layers = out_layers
        self.dropout = dropout
        self.embedding = MLPLayer(num_features, self.hid, num_layers=num_layers, dropout=dropout)
        self.cfr_encoder = torch.nn.Sequential(
            MLPLayer(num_features+num_exposure, 2*self.hid, num_layers=num_layers, dropout=dropout),
            torch.nn.ReLU(),
            MLPLayer(2*self.hid, self.hid, num_layers=num_layers, dropout=dropout, batchnorm=True)
        )
        self.cfr_decoder = torch.nn.Sequential(
            MLPLayer(self.hid, 2*self.hid, num_layers=num_layers, dropout=dropout),
            torch.nn.ReLU(),
            MLPLayer(2*self.hid, num_features+num_exposure, num_layers=num_layers, dropout=dropout),
        )
        self.relu = torch.nn.ReLU()
        self.use_cfr = use_cfr
        if out_layers > 1:
            self.hid_t0 = MLPLayer(self.hid, self.hid, num_layers=out_layers-1, dropout=dropout)
            self.hid_t1 = MLPLayer(self.hid, self.hid, num_layers=out_layers-1, dropout=dropout)
        else:
            self.hid_t0 = torch.nn.Identity()
            self.hid_t1 = torch.nn.Identity()
        delta = 0 if self.use_cfr else num_exposure
        self.out_t0 = torch.nn.Sequential(
                        torch.nn.Linear(self.hid+delta, self.hid+delta),
                        torch.nn.ReLU(),
                        torch.nn.Linear(self.hid+delta, 1)
        )
        self.out_t1 = torch.nn.Sequential(
                        torch.nn.Linear(self.hid+delta, self.hid+delta),
                        torch.nn.ReLU(),
                        torch.nn.Linear(self.hid+delta, 1)
        )
        if clip > 0:
            for p in self.parameters():
                p.register_hook(lambda grad: torch.clamp(grad, -clip, clip))
                
    def tarnet(self, features, exposure):
        emb = self.relu(self.embedding(features))
        return features, emb, features
    
    def cfr(self, features, exposure):
        inp = torch.cat([features, exposure], dim=1)
        emb = self.cfr_encoder(inp)
        emb = torch.relu(emb)
        out = torch.relu(self.cfr_decoder(emb))
        return inp, emb, out

    def forward(self, features, exposure):
        # features = torch.cat([f_emb, e_emb], dim=1)
        if self.use_cfr:
            inp, emb, out = self.cfr(features, exposure)
        else:
            inp, emb, out = self.tarnet(features, exposure)
        
        y0 = self.hid_t0(emb)
        y1 = self.hid_t1(emb)
        if not self.use_cfr:
            y0 = torch.cat([y0, exposure], dim=1)
            y1 = torch.cat([y1, exposure], dim=1)
        y0_pred = self.out_t0(y0).view(-1)
        y1_pred = self.out_t1(y1).view(-1)

        return y0_pred, y1_pred, (inp, emb, out)

# class TLearner(torch.nn.Module):
#     def __init__(self, num_features, num_exposure, num_hidden=32, out_layers=1, dropout=0., batchnorm=False, num_layers=1,  clip=0):
#         super(TLearner, self).__init__()
#         torch.manual_seed(9)
#         self.hid = num_hidden
#         # self.hid = num_features
#         self.out_layers = out_layers
#         self.dropout = dropout
#         # potential outcome
#         self.embedding = MLPLayer(num_features+num_exposure, self.hid, num_layers=1, dropout=dropout, batchnorm=batchnorm)
#         self.relu = torch.nn.ReLU()
#         self.bn = torch.nn.BatchNorm1d(self.hid, affine=True)
#         if out_layers > 1:
#             self.hid_t0 = MLPLayer(self.hid, self.hid, num_layers=num_layers, dropout=dropout, batchnorm=batchnorm)
#             self.hid_t1 = MLPLayer(self.hid, self.hid, num_layers=num_layers, dropout=dropout, batchnorm=batchnorm)
#         else:
#             self.hid_t0 = torch.nn.Identity()
#             self.hid_t1 = torch.nn.Identity()
        
#         self.out_t0 = torch.nn.Linear(self.hid, 1)
#         self.out_t1 = torch.nn.Linear(self.hid, 1)
#         if clip > 0:
#             for p in self.parameters():
#                 p.register_hook(lambda grad: torch.clamp(grad, -clip, clip))

        
        
#     def forward(self, features, exposure):
#         features = torch.cat([features, exposure], dim=1)
#         emb = self.relu(self.embedding(features))
#         emb = torch.relu(self.bn(emb))
#         # emb = self.relu(self.bn(emb))

#         y0 = self.hid_t0(emb)
#         y1 = self.hid_t1(emb)
#         y0_pred = self.out_t0(y0).view(-1)
#         y1_pred = self.out_t1(y1).view(-1)
#         return y0_pred, y1_pred, emb
    
class NetworkEffectTARNet(torch.nn.Module):
    def __init__(self, n_feat, n_exp, n_hidden=32, out_layers=1, dropout=0., num_layers=2, clip=0, use_cfr=False):
        super(NetworkEffectTARNet, self).__init__()
        self.t_learner = TLearner(n_feat, n_exp, n_hidden, out_layers=out_layers, dropout=dropout, num_layers=num_layers, clip=clip, use_cfr=use_cfr)
        self.feat_learner = TLearner(n_feat, n_hidden, out_layers=out_layers, dropout=dropout, num_layers=num_layers, clip=clip, use_cfr=use_cfr)
        self.decoder0 = torch.nn.Sequential(MLPLayer(n_exp, 4, num_layers=num_layers, dropout=dropout),
                                          torch.nn.ReLU(),
                                          MLPLayer(4, 1, num_layers=num_layers, dropout=dropout)
                                          )  
        self.decoder1 = torch.nn.Sequential(MLPLayer(n_exp, 4, num_layers=num_layers, dropout=dropout),
                                          torch.nn.ReLU(),
                                          MLPLayer(4, 1, num_layers=num_layers, dropout=dropout)
                                          )         
        self.exp_learner = TLearner(n_exp, n_hidden, out_layers=out_layers, dropout=dropout, num_layers=num_layers, clip=clip, use_cfr=use_cfr)
    
    def forward(self, f_emb, e_emb):
        # emb = torch.cat([f_emb, e_emb], dim=1)
        y0_pred, y1_pred, rep = self.t_learner(f_emb, e_emb)
        return y0_pred, 0, y1_pred, 0, rep
#         y0_f, y1_f, emb_f = self.feat_learner(f_emb)
#         y0_e, y1_e, emb_e = self.exp_learner(e_emb)
#         return y0_f, y0_e, y1_f, y1_e, emb_f+emb_e 

        
        
        
def get_kldiv_loss_with_uniform_dist(value, low=0, high=1, n_bins=100, eps=1e-8,
                                     kl_loss = torch.nn.KLDivLoss(reduction="none")):
    bin_size = (high - low)/n_bins
    bins = torch.arange(low, high+bin_size, bin_size)
    in_dist = torch.histogram(value.cpu(), bins=bins).hist
    in_probs = (in_dist/in_dist.sum()) + eps
    prior_probs = torch.ones_like(in_probs)*(1/(high - low))/n_bins
    return kl_loss(in_probs.log(), prior_probs)

def approx_uniform_prior_loss(samples, low=0, high=1, dim=0):
    s_mean, s_var, s_range = samples.mean(dim=dim), samples.var(dim=dim), samples.max(dim=dim)[0] - samples.min(dim=dim)[0]
    p_mean, p_var, p_range = (high -low)/2, (high -low)**2/12, (high - low)
    out = (s_mean - p_mean)**2 + (s_var - p_var)**2 + (s_range - p_range)**2
    uniform_loss = out.sum()
    bound_loss = F.relu(low - samples).sum() + F.relu(samples - high).sum()
    return uniform_loss + bound_loss

def tune_and_train_gnn_model(config, nodes_df, edges_df, train_index, val_index):
    ego_dataset = EgoDataset(nodes_df, edges_df)
    egonetGNN = EgoNetGNN(node_dim=ego_dataset.data.x.size(1),
                      node_hidden=config.get('node_hidden', 32),
                      edge_dim=ego_dataset.data.edge_attr.size(1),
                      num_layers=config.get('inlayers', 2),
                      outdim=config.get('outdim', 3),
                      e_hops=config.get('e_hops', 1),
                      local_structure_variant=config.get('local_structure_variant', False),
                      enable_mask=config.get('enable_mask', True)
                     )
    alpha_dist = config.get('alpha', 0.)
    tlearner = NetworkEffectTARNet(n_feat=egonetGNN.hdim_f, n_exp=egonetGNN.hdim_e, clip=config.get('clip', 3), num_layers=config.get('num_layers', 2), use_cfr=alpha_dist>0, n_hidden=config.get('node_hidden', 32), 
                                  out_layers=config.get('outlayers', 1))
    enable_tune = config.get('enable_tune', False)
    normY = config.get('normY', False)
    epochs = config.get('epochs', 100)
    l1_lambda = config.get('l1_lambda', 0.01)
    l2_lambda = config.get('l2_lambda', 1e-5)
    prior_lambda = config.get('prior_lambda', 1) #prior homogeneous exposure
    pos_lambda = config.get('pos_lambda', 1) #positivity
    bound_lambda = config.get('bound_lambda', 100)
    s_lambda = config.get('s_lambda', 0.)
    parameters = [{'params':egonetGNN.parameters()}]
    lrEnc = config.get('lr', 1e-2)
    lrEst = config.get('lr_est', 1e-1)
    print(f'LR_ENC: {lrEnc}, LR_EST: {lrEst}')
    optimizerEnc = torch.optim.Adam(parameters,
                                 lr=lrEnc, # Slower learning rate
                                 weight_decay=l2_lambda) 
    optimizerEst = torch.optim.Adam([{'params': tlearner.parameters()}],
                                    lr=lrEst, # Faster learning rate
                                    weight_decay=l2_lambda)
    schedulerEnc = torch.optim.lr_scheduler.StepLR(optimizerEnc,
                                          step_size=config.get('lr_step_size',epochs//4),
                                          gamma=config.get('lr_step_gamma', 0.5))
    schedulerEst = torch.optim.lr_scheduler.StepLR(optimizerEst,
                                      step_size=config.get('lr_step_size',epochs//4),
                                      gamma=config.get('lr_step_gamma', 0.5))
    criterion = torch.nn.MSELoss()  # Define loss criterion.
    bce = torch.nn.BCELoss()
    r2score = R2Score()
    train_index, val_index = train_test_split(np.arange(ego_dataset.data.num_nodes), 
                                              test_size=config.get('num_val', 0.2),
                                              stratify=ego_dataset.data.treatments,
                                              random_state=9)
    train_index, val_index = torch.LongTensor(train_index), torch.LongTensor(val_index)
    best_loss = float('inf')
    # early stopping
    eval_interval = config.get('eval_interval', 10)
    max_patience = config.get('max_patience', epochs)
    patience = 0
    
    train_ego_loader = GraphDataLoader(Subset(ego_dataset, train_index),
                                       batch_size=config.get('tr_batch_size', 250),
                                       shuffle=True, num_workers=config.get('tr_num_workers', 12))
    val_ego_loader = GraphDataLoader(Subset(ego_dataset, val_index),
                                     batch_size=config.get('val_batch_size', 500),
                                     shuffle=False, num_workers=config.get('val_num_workers', 8)) 
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    # ego_dataset.data = ego_dataset.data.cuda()
    egonetGNN = egonetGNN.to(device)
    tlearner = tlearner.to(device)

    if normY:
        tr_outcomes = ego_dataset.data.outcomes[train_index]
        ymean, ystd = tr_outcomes.mean(), tr_outcomes.std()
    else:
        ymean, ystd = None, None
    
    uni_dist = distributions.uniform.Uniform(0,1) # exposure range and prior distribution
    kl_loss = torch.nn.KLDivLoss(reduction="batchmean")

    for epoch in (range(epochs)):
        egonetGNN.train()
        tlearner.train()
        loss_train = 0.
        for b,batch in enumerate(train_ego_loader):
            optimizerEnc.zero_grad()
            optimizerEst.zero_grad()
            # egonetGNN.mask.grad = torch.zeros_like(egonetGNN.mask)
            h = egonetGNN.embed(ego_dataset.data)            
            batch = batch.to(device)
            f_emb, e_emb, prior, mask = egonetGNN(h, batch, ego_dataset.data.treatments)
            
            pos_loss = approx_uniform_prior_loss(e_emb)
            # out1_base = torch.sigmoid(egonetGNN.exp_embs1(torch.zeros((len(batch.ego_id), egonetGNN.expdim)).to(device)))
            # bound_loss = bce(out1_base, torch.zeros_like(out1_base)) + e_emb[:,-1].var()
            # emb = torch.cat([f_emb, e_emb], dim=1)
            y0_f, y0_e, y1_f, y1_e, rep = tlearner(f_emb,e_emb)
            y0_pred, y1_pred = y0_f+y0_e, y1_f+y1_e
            # y0_pred, y1_pred, rep = tlearner(f_emb, e_emb)
            Ts = ego_dataset.data.treatments[batch.ego_id].view(-1).to(batch.edge_index.device)
            Ys = ego_dataset.data.outcomes[batch.ego_id].view(-1).to(batch.edge_index.device)
            if normY:
                Ys = normalizeY(Ys, ymean, ystd)
            y_pred = torch.where(Ts > 0, y1_pred, y0_pred)
            pred_loss = criterion(y_pred, Ys)
            inp, rep, out = rep
            if alpha_dist > 0:
                rep_t1 = rep[(Ts > 0).nonzero()]
                rep_t0 = rep[(Ts < 1).nonzero()]
                dist, _ = wasserstein(rep_t1, rep_t0, cuda=batch.edge_index.device.type!='cpu')
                autoencoder_loss = criterion(out, inp).mean()
            else:
                dist = 0.
                autoencoder_loss = 0.
            if normY:
                est_effect = denormalizeY(y1_pred, ymean, ystd)- denormalizeY(y0_pred, ymean, ystd)
            else:
                est_effect = y1_pred - y0_pred
            if epoch >= epochs//4:
                smooth_coeff = torch.exp(-3*torch.var(est_effect)).detach()
            else:
                smooth_coeff = 0.
            l1_loss = 0.
            if l1_lambda > 0:
                modules = [egonetGNN]
                for module in modules:
                    for name, param in module.named_parameters():
                        if name not in ['epsilon', 'mask']:
                            l1_loss += torch.abs(param).mean()
            # p = torch.relu(egonetGNN.weight)
            mask_loss = 0
            if config.get('enable_mask', True):
                for param in [egonetGNN.mask]:
                    p = torch.sigmoid(param)
                    entropy_loss = (-p*torch.log(p) - (1-p)*torch.log(1-p)).mean()
                    sparsity_loss = p.mean()
                    mask_loss += entropy_loss + 0.1*sparsity_loss
                
            loss = (pred_loss  + alpha_dist * dist + autoencoder_loss + s_lambda*smooth_coeff*torch.var(est_effect) 
                    + l1_lambda*l1_loss  + mask_loss
                   + pos_lambda*pos_loss)
            loss_train += loss
            loss.backward()
            # egonetGNN.mask.grad.copy_(egonetGNN.mask.grad.data+dLdmask)
            optimizerEst.step()
            optimizerEnc.step()  # Update parameters based on gradients.
        schedulerEnc.step() # Update learning rate scheduler
        schedulerEst.step()
        
        if (epoch+1) % eval_interval == 0:
            with torch.no_grad():
                egonetGNN.eval()
                tlearner.eval()
                loss_val = 0
                r2_val = 0
                pos_val = 0
                bound_val = torch.FloatTensor([0.]).to(batch.edge_index.device)
                prior_val = torch.FloatTensor([0.]).to(batch.edge_index.device)
                h = egonetGNN.embed(ego_dataset.data)
                for batch in val_ego_loader:
                    batch = batch.to(device)
                    f_emb, e_emb, prior, prior_hat = egonetGNN(h, batch, ego_dataset.data.treatments)
                    emb = torch.cat([f_emb, e_emb], dim=1)
                    # y0_pred, y1_pred, rep = tlearner(f_emb, e_emb)
                    y0_f, y0_e, y1_f, y1_e, rep = tlearner(f_emb, e_emb)
                    y0_pred, y1_pred = y0_f+y0_e, y1_f+y1_e
                    Ts = ego_dataset.data.treatments[batch.ego_id].view(-1).to(batch.edge_index.device)
                    Ys = ego_dataset.data.outcomes[batch.ego_id].view(-1).to(batch.edge_index.device)
                    if normY:
                        y0_pred, y1_pred = denormalizeY(y0_pred, ymean, ystd), denormalizeY(y1_pred, ymean, ystd)
                    y_pred = torch.where(Ts > 0, y1_pred, y0_pred)

                    loss_val += criterion(y_pred, Ys)
                    pos_val += approx_uniform_prior_loss(e_emb)
                    val_dist = torch.FloatTensor([0])
                    r2_val += r2score.update(y_pred.view(-1,1),
                                            Ys.view(-1,1)).compute()
                loss_val = loss_val / len(val_ego_loader)
                r2_val = r2_val / len(val_ego_loader)
                pos_val = pos_val / len(val_ego_loader)
                if loss_val < best_loss:
                    # best_loss = loss_val
                    best_loss = loss_val
                    patience = 0
                else:
                    patience += 1
                # if (epoch+1) % eval_interval == 0:
                if enable_tune:
                    tune.report(loss=loss_val.item(), r2=r2_val.item(), positivity=pos_val.item(),
                    dist=val_dist.item(), regloss=(loss_val.item()+pos_val.item()))
                    if loss_val <= best_loss:
                        with tune.checkpoint_dir(step=epoch) as checkpoint_dir:
                            path = os.path.join(checkpoint_dir, "checkpoint_egonet")
                            torch.save(egonetGNN.state_dict(), path)
                            path = os.path.join(checkpoint_dir, "checkpoint_tarnet")
                            torch.save(tlearner.state_dict(), path)
                else:
                    print(f'''Epoch: {epoch}, Train loss: {loss_train.item()/len(train_ego_loader)}, Dist: {dist},
                        Val loss: {loss_val.item()}, Pos loss: {pos_val.item()},
                        Val Dist: {val_dist.item()}, Val r2: {r2_val.item()}''')

                if patience == max_patience and epoch>0.5*epochs:
                    break
    if not enable_tune:
        return egonetGNN, tlearner, ego_dataset
    else:
        tune.report(loss=loss_val.item(), r2=r2_val.item(),positivity=pos_val.item(),bound=bound_val.item(), prior=prior_val.item(),
                            dist=val_dist.item(), regloss=(loss_val.item()+bound_val.item()+pos_val.item()+prior_val.item()))
        # with tune.checkpoint_dir(step=epoch) as checkpoint_dir:
            # path = os.path.join(checkpoint_dir, "checkpoint_egonet")
            # torch.save(egonetGNN.state_dict(), path)
            # path = os.path.join(checkpoint_dir, "checkpoint_tarnet")
            # torch.save(tlearner.state_dict(), path)
        # passz
            
def train(sk, epochs=100, lr=1e-1, lr_est=1e-1, lr_decay=0.5,
          lr_step=50, weight_decay=1e-5, num_val=0.2, f_hid=32, in_layers=2,
          max_patience=10, e_hid=4, out_layers=1, dropout=0., alpha=0., clip=3., eval_interval=10,
          normY=False, verbose=0, exp_name='synthetic_egonet_gnn_tarnet', tr_batch_size=250, val_batch_size=500, pos_lambda=0.01, outdim=3, local_structure_variant=False, enable_mask=True):
    l1s = np.array([0.1])
    normY = False
    params = {
        'epochs': epochs,
        'l1_lambda': tune.grid_search(l1s.tolist() if normY else (10*l1s).tolist()),
        'lr_est': tune.grid_search([0.1, 0.04, 0.02, 0.01]),
        's_lambda': 0.,#tune.grid_search([0.1, 1]),
        'l2_lambda': weight_decay,
        'tr_batch_size': tr_batch_size,
        'lr': tune.grid_search([0.01]),
        'enable_tune': True,
        'val_batch_size':val_batch_size,
        'eval_interval':2,
        'max_patience':50,
        'tr_num_workers':12,
        'normY':False,
        'dropout':dropout,
        'prior_lambda': 0,
        'pos_lambda': tune.grid_search([pos_lambda]),
        'bound_lambda': 0,
        'num_layers': in_layers,
        'inlayers': in_layers,
        'lr_step_size': lr_step,
        'alpha': alpha,
        'lr_gamma': lr_decay,
        'local_structure_variant': local_structure_variant,
        'enable_mask': enable_mask,
        'outdim': outdim,
        'num_val': num_val
    }    

    # normY = params.get('normY', False)
    num_samples=1
    time_budget_s = 6000
    train_index, val_index = train_test_split(range(len(sk.nodes_df)), 
                                              test_size=params.get('num_val', 0.2),
                                              stratify=sk.nodes_df['X'].values,
                                              random_state=9)
    trials = tune.run(tune.with_parameters(tune_and_train_gnn_model,
                                           nodes_df=sk.nodes_df, edges_df=sk.edges_df,
                                           train_index=train_index, val_index=val_index),
                    config=params,
                    # scheduler='medianstopping',
                    # search_alg='blendsearch',
                    metric="loss",
                    mode="min",
                    resources_per_trial={'cpu':12, 'gpu':0.1, 'memory':2*1024*1024*1024},
                    time_budget_s=time_budget_s,
                    verbose=verbose,
                    num_samples=num_samples,
                    local_dir='/tmp/ray_results/tune_and_train_gnn_model',
                    name=exp_name,
                    max_concurrent_trials=8,
                   )
    return trials, train_index, val_index
    

def evaluate(sk, ymean, ystd, trials, metric, measure='min', normY=False, flipped=False):
    scope = "all" if metric=='loss' else "all"
    best_trial = trials.get_best_trial(metric, measure, scope)
    config = best_trial.config
    print(best_trial.checkpoint.value)
    # print(config)
    checkpoint_value = getattr(best_trial.checkpoint, "dir_or_data", None) or best_trial.checkpoint.value
    egonet_state = torch.load(os.path.join(checkpoint_value, "checkpoint_egonet"))
    tarnet_state = torch.load(os.path.join(checkpoint_value, "checkpoint_tarnet"))
    ego_dataset = EgoDataset(sk.nodes_df, sk.edges_df)
    egonetGNN = EgoNetGNN(node_dim=ego_dataset.data.x.size(1),
                      node_hidden=config.get('f_hid', 32),
                      edge_dim=ego_dataset.data.edge_attr.size(1),
                      num_layers=config.get('inlayers', 2),
                      outdim=config.get('outdim', 3),
                      e_hops=config.get('e_hops', 1),
                      local_structure_variant=config.get('local_structure_variant', False),
                      enable_mask=config.get('enable_mask', True),
                      dropout=config.get('dropout', 0)
                     )
    alpha_dist = config.get('alpha', 0.)
    tlearner = NetworkEffectTARNet(n_feat=egonetGNN.hdim_f, n_exp=egonetGNN.hdim_e, clip=config.get('clip', 3), num_layers=config.get('num_layers', 2), use_cfr=alpha_dist>0, out_layers=config.get('outlayers', 1))

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    # device = 'cpu'
    # ego_dataset = EgoDataset(sk.nodes_df, sk.edges_df)
    egonetGNN = egonetGNN.to(device)
    tlearner = tlearner.to(device)

    egonetGNN.load_state_dict(egonet_state)
    tlearner.load_state_dict(tarnet_state)
    # device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    normY = config.get('normY', False)
    ego_loader = GraphDataLoader(ego_dataset, batch_size=sk.N, shuffle=False, num_workers=1)
    with torch.no_grad():
        egonetGNN.eval()
        tlearner.eval()
        if config.get('enable_mask', True):
            print("\nMask:", torch.sigmoid(egonetGNN.mask))
        h = egonetGNN.embed(ego_dataset.data)
        for batch in ego_loader:
            batch = batch.to(device)
            f_emb, e_emb, prior, prior_hat = egonetGNN(h, batch, ego_dataset.data.treatments)
            emb = torch.cat([f_emb, e_emb], dim=1)
            # print(emb[:,-6:])
            # y0_pred, y1_pred, rep = tlearner(emb)
            y0_f, y0_e, y1_f, y1_e, rep = tlearner(f_emb, e_emb)
            y0_pred, y1_pred = y0_f+y0_e, y1_f+y1_e
            if normY:
                y0_pred, y1_pred = denormalizeY(y0_pred, ymean, ystd), denormalizeY(y1_pred, ymean, ystd)
            Ts = ego_dataset.data.treatments[batch.ego_id].view(-1).to(batch.edge_index.device)
            Ys = ego_dataset.data.outcomes[batch.ego_id].view(-1).to(batch.edge_index.device)
            y_pred_pi = torch.where(Ts > 0, y1_pred, y0_pred)
            direct_effect = y1_pred - y0_pred
            if flipped: #TODO construct this based on fraction to be flipped
                t_int = (1 - ego_dataset.data.treatments[batch.subset].to(batch.edge_index.device))
            else:
                t_int = torch.zeros_like(batch.subset).to(batch.edge_index.device).float().view(-1,1)

            f_emb0, e_emb0, prior0, _ = egonetGNN(h, batch, ego_dataset.data.treatments, int_t=t_int)
            emb_0 = torch.cat([f_emb0, e_emb0], dim=1)
            # print(emb_0[:,-6:])
            # y0_pred, y1_pred, rep = tlearner(emb_0)
            y0_f, y0_e, y1_f, y1_e, rep = tlearner(f_emb0, e_emb0)
            y0_pred, y1_pred = y0_f+y0_e, y1_f+y1_e
            if normY:
                y0_pred, y1_pred = denormalizeY(y0_pred, ymean, ystd), denormalizeY(y1_pred, ymean, ystd)
            y_pred_0 = torch.where(Ts > 0, y1_pred, y0_pred)
            peer_effect = y_pred_pi - y_pred_0
            if flipped:
                true_ipe = sk.true_ipe[batch.ego_id.cpu().numpy()] - sk.true_ipe_f[batch.ego_id.cpu().numpy()]
                true_ide = sk.true_ide[batch.ego_id.cpu().numpy()] - sk.true_ide_f[batch.ego_id.cpu().numpy()]
            else:
                true_ipe = sk.true_ipe[batch.ego_id.cpu().numpy()]
                true_ide = sk.true_ide[batch.ego_id.cpu().numpy()]
            ipe_ate = np.abs(true_ipe.mean() - peer_effect.cpu().numpy().mean())
            ipe_pehe = np.sqrt(((true_ipe -peer_effect.cpu().numpy())**2).mean())
            ipe_avg = np.sqrt(np.mean((true_ipe - peer_effect.mean().cpu().numpy())**2))
            ide_ate = np.abs(true_ide.mean() - direct_effect.cpu().numpy().mean())
            ide_pehe = np.sqrt(((true_ide -direct_effect.cpu().numpy())**2).mean())
            ide_avg = np.sqrt(np.mean((true_ide - direct_effect.mean().cpu().numpy())**2))  
            fact_y_mse = ((Ys - y_pred_pi)**2).mean()
            coun_y_mse = ((torch.FloatTensor(sk.Y_cf).to(Ys.device) - y_pred_0)**2).mean()
            corr_matrix = torch.corrcoef(torch.cat([e_emb.cpu(), prior.cpu(), torch.Tensor(sk.true_ipe).view(-1,1)], dim=1).T)
            f_corr = corr_matrix[:,-1][:-1].numpy().tolist()
            corr_matrix = torch.corrcoef(torch.cat([e_emb0.cpu(), prior0.cpu(), torch.Tensor(sk.true_ipe_f).view(-1,1)], dim=1).T)
            cf_corr = corr_matrix[:,-1][:-1].numpy().tolist()            
            return ide_ate, ide_pehe, ide_avg, ipe_ate, ipe_pehe, ipe_avg, fact_y_mse.item(), coun_y_mse.item(), config, checkpoint_value, f_corr, cf_corr

def generate_ground_truth_effects(sk, functions, flipped):
    dfY = sk.nodes_df.copy()
    true_ide = sk.true_ide.copy()
    true_ipe = sk.true_ipe.copy()
    if flipped:
        sk.nodes_df["X'"] = 1 - sk.nodes_df['X']
    else:
        sk.nodes_df["X'"] = 0
    Y_f, sk = functions.Y(sk)
    sk.Y_cf = Y_f
    sk.true_ide_f = sk.true_ide.copy()
    sk.true_ipe_f = sk.true_ipe.copy()
    sk.true_ide = true_ide
    sk.true_ipe = true_ipe
    return sk


def main():
    parser = argparse.ArgumentParser(description='Run EgoNet GNN')
    parser.add_argument('--config', type=str, help='YAML file with config for experiments')
    # parser.add_argument('--exposure', type=str, choices=['hom', 'het', 'both', 'no'], default='both',
                       # help='Experiment for homogeneous or heterogeneous exposure') 
    parser.add_argument('--maxiter', type=int, default=100, help='Maximum epochs')
    parser.add_argument('--val', type=float, default=0.2, help='Fraction of nodes used for validation and early stopping')
    parser.add_argument('--lr', type=float, default=0.1, help='Learning rate for encoder')
    parser.add_argument('--lrest', type=float, default=0.1, help='Learning rate for learner')
    parser.add_argument('--lrstep', type=int, default=50, help='Change LR after N steps')
    parser.add_argument('--lrgamma', type=float, default=0.5, help='lr=gamma*lr after N steps')
    parser.add_argument('--weight_decay', type=float, default=1e-5, help='Regularization')
    parser.add_argument('--clip', type=float, default=3, help='Clip gradient')
    parser.add_argument('--max_patience', type=int, default=10, help='Early stopping if loss not improved')
    parser.add_argument('--fdim', type=int, default=32, help='Hidden layer (node embedding) dimension')
    parser.add_argument('--edim', type=int, default=4, help='Hidden layer (edge embedding) dimension')
    parser.add_argument('--dropout', type=float, default=0.0, help='Dropout')  
    parser.add_argument('--inlayers', type=int, default=2, help='MLP layers for feature/exposure mapping')
    parser.add_argument('--alpha', type=float, default=0., help='Alpha like CFR estimator')
    parser.add_argument('--normY', type=int, default=0, choices=[0,1], help='Normalize Y')
    parser.add_argument('--pos_lambda', type=float, default=0.01, help='Positivity loss lambda')
    parser.add_argument('--local_structure', type=int, default=0, help='Local Structure Only')
    parser.add_argument('--mask', type=int, default=1, help='Enable mask')
    parser.add_argument('--outdim', type=int, default=3, help='Output peer exposure dim divided by two')
    parser.add_argument('--verbose', type=int, default=0, help='Verbose for parameters tuning')
    parser.add_argument('--reg', type=int, default=0., choices=[0,1], help='Variance smoothing regularization')
    parser.add_argument('--outfolder', type=str, default='../results', help='Folder to output records')
    
    args = parser.parse_args()
    estimator = 'EgoNetGNN-' + ('TARNet' if args.alpha == 0 else 'CFR')
    if args.local_structure>0:
        estimator += '-LS'
    if args.mask<1:
        estimator += '-NoMask'
    config = None
    exp_name = args.config.split('/')[-1].replace('.yaml', '')
    with open(args.config, 'r') as config_file:
        config = yaml.safe_load(config_file)
        print(config)
    model = config['model']
    nscm = NSCM(model)
    print(nscm.model)    
    seeds = config['network']['seeds']
    seed_start = config['network'].get('seed_start', 0)
    net_types = config['network']['skeleton_type']
    Ns = config['network']['N']
    ms = config['network']['m']
    ps = config['network']['p']
    function_config = config['functions']
    experiment = config['experiment']
    flipped = config.get('flipped', 0) > 0 #binary for now
    now = datetime.now()
    suffix = now.strftime('%Y-%m-%d-%H-%M')
    out_file = os.path.join(args.outfolder, f'records_{estimator}_{exp_name}_{suffix}.csv')
    records = []
    normX, normY = True, args.normY>0
    print(f"========normX: {normX}, normY: {normY}=========")
    for seed in (range(seed_start, seed_start+seeds)):
        for net_type in net_types:
            for N in Ns:
                for m,p in zip(ms, ps):
                    # set_seed(seed)
                    # sk = NetworkSkeleton(nscm, net_type, seed=seed, N=N, m=m, p=p)
                    for param, values in experiment.items():
                        for value in values:
                            set_seed(seed)
                            sk = NetworkSkeleton(nscm, net_type, seed=seed, N=N, m=m, p=p, n_blks=int(1/p))
                            function_config['taus'][param] = value
                            functions = FunctionsSetupSemiLinear(seed=seed, **function_config)
                            sk.instance(functions)
                            sk = generate_ground_truth_effects(sk, functions, flipped)
                            print(sk.true_ipe, sk.true_ipe_f)
                            # device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")          
                            trials, train_index, val_index = train(sk,
                                        epochs=args.maxiter,
                                        lr=args.lr,
                                        lr_est=args.lrest,
                                        weight_decay=args.weight_decay,
                                        num_val=args.val,
                                        f_hid=args.fdim,
                                        e_hid=args.edim,
                                        normY=normY,
                                        dropout=args.dropout,
                                        in_layers=args.inlayers,
                                        alpha=args.alpha,
                                        lr_decay=args.lrgamma,
                                        lr_step=args.lrstep,
                                        clip=args.clip,
                                        verbose=args.verbose,
                                        exp_name=exp_name,
                                        pos_lambda=args.pos_lambda,
                                        outdim=args.outdim,
                                        max_patience=args.max_patience,
                                        enable_mask=args.mask>0,
                                        local_structure_variant=args.local_structure>0
                                        )
                            ymean, ystd = sk.nodes_df['Y'].iloc[train_index].mean(), sk.nodes_df['Y'].iloc[train_index].std()
                            record = {
                                'net_type': net_type, 'N': N, 'm': m, 'p': p, 'seed':seed,
                                # 'learner': learner, 'adjustment': adjustment,
                                param: value[0] if type(value)==list else value,
                                'estimator': estimator, 'gnn': 'EgoGCN',
                            }
                            for metric in ['loss', 'r2']:
                                measure = 'max' if metric=='r2' else 'min'
                                err_ate_ide, err_pehe_ide, err_avg_ide, err_ate_ipe, err_pehe_ipe, err_avg_ipe, fact_y_mse, coun_y_mse, best_cfg, checkpoint_value, f_corr, cf_corr = evaluate(sk, ymean, ystd, trials, metric, measure, normY=normY, flipped=flipped)
                                # record[f'err_ate_ide_{metric}'] = err_ate_ide
                                # record[f'err_pehe_ide_{metric}'] = err_pehe_ide
                                # record[f'err_avg_ide_{metric}'] = err_avg_ide
                                record[f'err_ate_ipe_{metric}'] = err_ate_ipe
                                record[f'err_pehe_ipe_{metric}'] = err_pehe_ipe
                                # record[f'err_avg_ipe_{metric}'] = err_avg_ipe
                                record[f'err_mse_y_{metric}'] = fact_y_mse
                                record[f'err_mse_cy_{metric}'] = coun_y_mse
                                record[f'cfg_{metric}'] = best_cfg
                                record[f'checkpoint_{metric}'] = checkpoint_value
                                record[f'corr_obs_{metric}'] = f_corr
                                record[f'corr_cf_{metric}'] = cf_corr

                            print(record)
                            records.append(record)
                    recordDf = pd.DataFrame(records)
                    recordDf.to_csv(out_file, index=False)

if __name__=='__main__':
    torch.use_deterministic_algorithms(True, warn_only=True)
    main() 
                            