This script generates a **federated version** of the  dataset with support for **IID / non-IID** settings, and automatic generation of train/validation/test splits.
## Prepare the Raw Data

Download and save the original common Adult dataset as a CSV file: (same as other dataset)
```bash
mkdir -p TailorFed/dataset/adultDataset/rawdata
# Assume data.csv is the merged Adult dataset
mv data.csv TailorFed/dataset/adultDataset/rawdata/
```
Make sure `data.csv` contains the full set of features and the target column is labeled `income`.
---
# Generate Federated Data Splits
Run the `generate_adult.py` script as follows:
```bash
python generate_adult.py <noniid|iid> 
```
```bash
# Non-IID
python generate_adult.py noniid - dir
```
```bash
# IID + balanced split
python generate_adult.py iid balance -
```
---
# Output Directory Structure
After running the script, the following structure will be created under `TailorFed/dataset/adultDataset/`:
```
adultDataset/
├── config.json         # Configuration info
├── train/              # Federated training data for each client
├── valid/              # Federated validation data for each client
└── test/               # Federated test data for each client
```
---

## Run the Framework
Once the dataset is ready, start federated training:
```bash
python main.py --dataset adultDataset --algorithm TailorFed --model cnn --num_clients 10 ...
```
Example:
```bash
python main.py -data adultDataset -algo TailorFed -m cnn -nc 10 -gr 100 -ls 5 -lr 0.01
```
## Project Structure
```
TailorFed/
├── dataset/
│   └── utils/
│       ├── generate_adult.py       # Partition Adult dataset
│       └── generate_com.py         # Partition COMPAS dataset
│
├── system/
│   └── flcore/
│       ├── clients/
│       │   ├── clientbase.py       # Base client
│       │   └── clientTailorFed.py  # TailorFed-specific client
│       ├── servers/
│       │   ├── serverbase.py       # Base server
│       │   └── serverTailorFed.py  # TailorFed-specific server
│       ├── optimizers/
│       │   └── fedoptimizer.py     # Custom FL optimizers
│       └── trainmodel/
│           └── models.py           # Model architectures
│
├── get_mean_std.py                 # Compute mean/std from output
└── main.py                         # Main entry point
```

---
## Recommended Command

```bash
# Recommended setup for real-world experiments: non-IID and imbalanced
python generate_adult.py noniid - -
python main.py -data adultDataset -algo TailorFed -m cnn -nc 10 -gr 100 -ls 5 -lr 0.01
```


