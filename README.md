# EgoNetGNN

Here is the brief overview of the code structure:
- `configs`: Configuration file for different experimental setup
- `data`: BlogCatalog and Flicker network data with node attributes that is used for semisynthetic data generation
- `models`: A simple network structural causal model (NSCM) for synthetic data generation
- `src`: Source code for experiments including proposed method, baselines, and data generation
- `results`: Folder to store results
- `environment.yml`: Anaconda environment for all dependencies used (borrowed from INE-TARNet [1])

**Note:This repository is shared for the reproducibility of EgoNetGNN's results. The implementation for baselines are not shared yet. We will add them in future if related works permits us to share their models publicly.**

If you find this repository useful in your research, please cite:

**Shishir Adhikari, Sourav Medya, and Elena Zheleva.** *Learning Exposure Mapping Functions for Inferring Heterogeneous Peer Effects.* International Conference on Learning Representations (ICLR), 2026, pp. 49057–49083. 

```
@inproceedings{adhikari-iclr26,
title = {Learning Exposure Mapping Functions for Inferring Heterogeneous Peer Effects},
author = {Adhikari, Shishir and Medya, Sourav and Zheleva, Elena},
booktitle = {International Conference on Learning Representations},
volume = {2026},
pages = {49057--49083},
year = {2026}
}
```

### Importing and activating environment
```
conda env create -f environment.yml
conda activate ide_net
```

### Running EgoNetGNN

```
cd src
python run_generic_egonet_gnn_synthetic.py --config ../configs/<synthetic_experiment_config>.yaml  --outfolder <folder_to_output_results>

python run_egonet_gnn_semisynthetic.py --config ../configs/<semisynthetic_experiment_config>.yaml --net <BlogCatalog or Flickr> --outfolder <folder_to_output_results>
```
Use `python <filename.py> --help` to view all options.

For example:

```
python run_egonet_gnn_semisynthetic.py --help

usage: run_egonet_gnn_semisynthetic.py [-h] [--config CONFIG]
                                       [--net {BlogCatalog,Flickr}]
                                       [--maxiter MAXITER] [--val VAL]
                                       [--lr LR] [--lrest LREST]
                                       [--lrstep LRSTEP] [--lrgamma LRGAMMA]
                                       [--weight_decay WEIGHT_DECAY]
                                       [--clip CLIP]
                                       [--max_patience MAX_PATIENCE]
                                       [--fdim FDIM] [--edim EDIM]
                                       [--dropout DROPOUT]
                                       [--inlayers INLAYERS] [--alpha ALPHA]
                                       [--normY {0,1}]
                                       [--pos_lambda POS_LAMBDA]
                                       [--outdim OUTDIM]
                                       [--aug_edges AUG_EDGES]
                                       [--verbose VERBOSE]
                                       [--local_structure LOCAL_STRUCTURE]
                                       [--mask MASK] [--outfolder OUTFOLDER]

Run EgoNet GNN

optional arguments:
  -h, --help            show this help message and exit
  --config CONFIG       YAML file with config for experiments
  --net {BlogCatalog,Flickr}
                        Network for semi-synthetic data
  --maxiter MAXITER     Maximum epochs
  --val VAL             Fraction of nodes used for validation and early
                        stopping
  --lr LR               Learning rate for encoder
  --lrest LREST         Learning rate for learner
  --lrstep LRSTEP       Change LR after N steps
  --lrgamma LRGAMMA     lr=gamma*lr after N steps
  --weight_decay WEIGHT_DECAY
                        Regularization
  --clip CLIP           Clip gradient
  --max_patience MAX_PATIENCE
                        Early stopping if loss not improved
  --fdim FDIM           Hidden layer (node embedding) dimension
  --edim EDIM           Hidden layer (edge embedding) dimension
  --dropout DROPOUT     Dropout
  --inlayers INLAYERS   MLP layers for feature/exposure mapping
  --alpha ALPHA         Alpha like CFR estimator
  --normY {0,1}         Normalize Y
  --pos_lambda POS_LAMBDA
                        Positivity loss lambda
  --outdim OUTDIM       Output peer exposure dim divided by two
  --aug_edges AUG_EDGES
                        Add or remove percentage of edges (e.g., 0.1 or -0.1)
                        to test performance on noisy data
  --verbose VERBOSE     Verbose for parameters tuning
  --local_structure LOCAL_STRUCTURE
                        Local Structure Only
  --mask MASK           Enable mask
  --outfolder OUTFOLDER
                        Folder to output records
```

### References
[1] Shishir Adhikari, Elena Zheleva. Inferring Individual Direct Causal Effects Under Heterogeneous Peer Influence. Machine Learning Journal 2025.
