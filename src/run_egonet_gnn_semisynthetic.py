import argparse
import numpy as np
import torch
import torch.nn.functional as F
import pandas as pd
from timeit import default_timer as timer

import time
import random
import os
from tqdm import tqdm
import random
import yaml
from datetime import datetime
from run_generic_egonet_gnn_synthetic import *
from SemiSyntheticData import BlogCatalogData, FlickrData
from torch_geometric.utils.augmentation import add_random_edge
from torch_geometric.utils import dropout_edge



def load_data(ssData, seed, **config):
    ssData.reset_params(seed)
    treatments = ssData.treatments()
    outcomes = ssData.outcomes(seed, treatments, **config)
    nodesDf = pd.DataFrame(ssData.features.numpy())
    nodesDf['X'] = treatments
    nodesDf['Y'] = outcomes
    
    edges = np.vstack([ssData.row.numpy(), ssData.col.numpy()]).T
    edges = list(map(tuple, edges))
    edgesDf = pd.DataFrame(np.ones((len(edges), 1)), index=edges)
    return nodesDf, edgesDf

def add_or_remove_random_edges(ssData, p):
    edge_index = torch.stack([ssData.row, ssData.col])
    if p > 0:
        new_edge_index, added_edge_index = add_random_edge(edge_index, p=p, force_undirected=True, num_nodes=ssData.N)
    elif p < 0:
        new_edge_index, edge_mask = dropout_edge(edge_index, p=abs(p), force_undirected=True)
    else:
        return ssData.edges_df

    edges = new_edge_index.T.numpy()
    edges = list(map(tuple, edges))
    edgesDf = pd.DataFrame(np.ones((len(edges), 1)), index=edges)
    return edgesDf

def generate_ground_truth_effects_semi_synthetic(sk, config, seed, flipped=False):
    true_ide = sk.true_ide
    true_ipe = sk.true_ipe
    treatments = torch.FloatTensor(sk.nodes_df['X'].values)
    if flipped:
        config['treatments_int'] = 1 - treatments
    else:
        config['treatments_int'] = treatments - treatments
    
    Y_cf = sk.outcomes(seed, treatments, **config)
    sk.Y_cf = Y_cf
    sk.true_ide_f = sk.true_ide.numpy()
    sk.true_ipe_f = sk.true_ipe.numpy()
    sk.true_ide = true_ide.numpy()
    sk.true_ipe = true_ipe.numpy()
    return sk


def main():
    parser = argparse.ArgumentParser(description='Run EgoNet GNN')
    parser.add_argument('--config', type=str, help='YAML file with config for experiments')
    parser.add_argument('--net', type=str, default='BlogCatalog', choices=['BlogCatalog', 'Flickr'], help='Network for semi-synthetic data')

    # parser.add_argument('--exposure', type=str, choices=['hom', 'het', 'both', 'no'], default='both',
                       # help='Experiment for homogeneous or heterogeneous exposure') 
    parser.add_argument('--maxiter', type=int, default=100, help='Maximum epochs')
    parser.add_argument('--val', type=float, default=0.2, help='Fraction of nodes used for validation and early stopping')
    parser.add_argument('--lr', type=float, default=0.1, help='Learning rate for encoder')
    parser.add_argument('--lrest', type=float, default=0.1, help='Learning rate for learner')
    parser.add_argument('--lrstep', type=int, default=25, help='Change LR after N steps')
    parser.add_argument('--lrgamma', type=float, default=0.5, help='lr=gamma*lr after N steps')
    parser.add_argument('--weight_decay', type=float, default=1e-6, help='Regularization')
    parser.add_argument('--clip', type=float, default=3, help='Clip gradient')
    parser.add_argument('--max_patience', type=int, default=10, help='Early stopping if loss not improved')
    parser.add_argument('--fdim', type=int, default=32, help='Hidden layer (node embedding) dimension')
    parser.add_argument('--edim', type=int, default=4, help='Hidden layer (edge embedding) dimension')
    parser.add_argument('--dropout', type=float, default=0.0, help='Dropout')  
    parser.add_argument('--inlayers', type=int, default=2, help='MLP layers for feature/exposure mapping')
    parser.add_argument('--alpha', type=float, default=0., help='Alpha like CFR estimator')
    parser.add_argument('--normY', type=int, default=0, choices=[0,1], help='Normalize Y')
    parser.add_argument('--prior_lambda', type=float, default=0.1, help='Prior loss lambda')
    parser.add_argument('--pos_lambda', type=float, default=0.01, help='Positivity loss lambda')
    parser.add_argument('--outdim', type=int, default=3, help='Output peer exposure dim divided by two')
    parser.add_argument('--aug_edges', type=float, default=0, help='Add or remove percentage of edges (e.g., 0.1 or -0.1) to test performance on noisy data')
    parser.add_argument('--verbose', type=int, default=0, help='Verbose for parameters tuning')
    parser.add_argument('--reg', type=int, default=0., choices=[0,1], help='Variance smoothing regularization')
    parser.add_argument('--local_structure', type=int, default=0, help='Local Structure Only')
    parser.add_argument('--mask', type=int, default=1, help='Enable mask')    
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
    config = None
    exp_name = args.config.split('/')[-1].replace('.yaml', '')
    with open(args.config, 'r') as config_file:
        config = yaml.safe_load(config_file)
        print(config)   
    seeds = config['seeds']
    seed_start = config.get('seed_start', 0)
    experiment = config['experiment']
    flipped = config.get('flipped', 0) > 0
    now = datetime.now()
    suffix = now.strftime('%Y-%m-%d-%H-%M')
    out_file = os.path.join(args.outfolder, f'records_{estimator}_{exp_name}_{suffix}_{args.aug_edges}.csv')
    records = []

    if args.net == 'BlogCatalog':
        ssData = BlogCatalogData()
    elif args.net == 'Flickr':
        ssData = FlickrData()
    else:
        raise Exception("Invalid choice")
    normX, normY = False, args.normY>0
    print(f"========normX: {normX}, normY: {normY}=========")
    net_type = args.net
    for seed in (range(seed_start, seed_start+seeds)):
        for param, values in experiment.items():
            for value in values:
                config[param] = value
                set_seed(seed)
                nodesDf, edgesDf = load_data(ssData, seed, **config)
                ssData.nodes_df = nodesDf
                ssData.edges_df = edgesDf
                sk = generate_ground_truth_effects_semi_synthetic(ssData, config, seed, flipped=flipped)
                print(sk.true_ipe, sk.true_ipe_f)
                start_time = datetime.now()

                if args.aug_edges != 0:
                    edgesDf = add_or_remove_random_edges(sk, p=args.aug_edges)
                    sk.edges_df = edgesDf
                    print(f"Augmented {args.aug_edges*100} % random edges")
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
                end_time = datetime.now()
                diff = end_time - start_time
                ymean, ystd = sk.nodes_df['Y'].iloc[train_index].mean(), sk.nodes_df['Y'].iloc[train_index].std()
                record = {
                    'net_type': net_type, 'seed':seed, 'train_time':diff.seconds,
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
                            