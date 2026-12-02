# HCGL-Mamba

HCGL-Mamba is a traffic flow forecasting method that combines node clustering, graph learning, and Mamba. It groups traffic nodes according to historical patterns, learns complementary spatial relations while preserving the road topology, and uses bidirectional Mamba to capture temporal dependencies for multi-step forecasting.

## Files

```text
HCGL-Mamba/
├── config.py          # Data paths, model parameters, and training settings
├── preprocess.py      # Node clustering and graph construction
├── model.py           # Model implementation
├── train.py           # Training, validation, and testing
├── DATA.md            # Data preparation instructions
├── requirements.txt   # Dependencies and installation notes
└── .gitignore         # Excludes local data and generated outputs
```

## Implementation principles

- Split data chronologically into training, validation, and test sets, with a default ratio of `6:2:2`.
- Use only the training period for clustering, data-driven graph construction, and normalization statistics to avoid data leakage.
- Select the best model using validation MAE, then evaluate it on the test set.

## Environment

Dependencies, reference versions, and installation notes are provided in [requirements.txt](requirements.txt). Training requires a CUDA-enabled PyTorch and native Mamba installation.

## Data layout

The default configuration uses PEMS03:

```text
dataset/
└── PEMS03/
    ├── PEMS03.npz
    └── PEMS03_adjacency_matrix.csv
```

Set data paths and experiment parameters in `config.py`. See [DATA.md](DATA.md) for input formats and preparation details.

## Usage

Run the following commands from the project root.

### 1. Clustering and graph preprocessing

```bash
python preprocess.py
```

This step performs node clustering on the training data and saves the clustering-related information and graph structures required by the model.

### 2. Training and evaluation

```bash
python train.py
```

The script loads the preprocessing results, trains the model, selects the best validation checkpoint, and evaluates the test set. The checkpoint and test metrics are saved under `results/PEMS03/horizon_<output_len>/` by default.
