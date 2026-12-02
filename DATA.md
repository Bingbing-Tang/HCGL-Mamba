# Data Preparation

Dataset files are obtained separately and are not included in this repository. PEMS03, PEMS04, PEMS07, and PEMS08 are available from the [ASTGNN data repository](https://github.com/guoshnBJTU/ASTGNN/tree/main/data).

## Expected layout

The default PEMS03 paths are:

```text
dataset/
└── PEMS03/
    ├── PEMS03.npz
    └── PEMS03_adjacency_matrix.csv
```

Change the corresponding paths in `config.py` when using another dataset. Relative paths are resolved from the directory where the commands are run.

## Traffic data

The NPZ file must contain an array named `data` with shape `(T, N, F)`, where `T` is the number of time steps, `N` is the number of nodes, and `F` is the number of features.

The default configuration uses the first feature (`raw_feature_dim=1`) and predicts feature index `0`. The source data are sampled every five minutes. Input arrays must contain finite values.

## Road adjacency

The adjacency CSV must contain a header row and a row-index column. The loader uses `pd.read_csv(path, index_col=0)`; the remaining numeric block must be an `N x N` matrix.

Use nonnegative, symmetric road affinities with a zero diagonal. The row and column order must match the node order in the traffic tensor. The loader does not automatically reorder sensor IDs or convert an edge list. If the downloaded road file contains `from,to,distance` rows, convert it to the required affinity matrix using the correct sensor-ID mapping before preprocessing.

## Preprocessing

After configuring the paths, run:

```bash
python preprocess.py
```

Clustering and graph construction use only the training period. The default procedure samples complete training weeks, builds traffic-pattern prototypes, performs K-Medoids clustering, identifies behavior-deviating nodes, and constructs the road, functional, semantic, and Steiner graphs. At least one complete week of training data is required. Prototype downsampling is used only for graph construction; training retains the original sampling frequency.

The default output directory is:

```text
results/PEMS03/artifacts/PEMS03/
├── graph_bundle.npz
└── preprocess_summary.json
```

`graph_bundle.npz` stores the four graph matrices, normal-node cluster membership, outlier soft assignments, and node masks required for training. `preprocess_summary.json` records preprocessing statistics.

Then run:

```bash
python train.py
```

Re-run preprocessing when changing the dataset, node order, training ratio, selected features, clustering settings, or graph-construction settings. The same graph bundle can be reused for different forecasting horizons when these settings remain unchanged.
