import os
import sys
import random
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from scipy.sparse import csr_matrix
from TailorFed.dataset.utils.dataset_utils import separate_data, split_data, save_file
random.seed(1)
np.random.seed(1)
num_clients = 10
dir_path = "/TailorFed/dataset/compasDataset/"

def force_repartition():
    train_path = os.path.join(dir_path, "train/")
    test_path = os.path.join(dir_path, "test/")
    config_path = os.path.join(dir_path, "config.json")
    valid_path = os.path.join(dir_path, "valid/")

    for path in [train_path, test_path, valid_path]:
        if not os.path.exists(path):
            os.makedirs(path)
def generate_TabularDataset(dir_path, num_clients, niid, balance, partition):
    force_repartition()

    os.makedirs(os.path.join(dir_path, "train/"), exist_ok=True)
    os.makedirs(os.path.join(dir_path, "test/"), exist_ok=True)
    # Load COMPAS data
    rawdata_path = os.path.join(dir_path, "rawdata", "data.csv")
    data = pd.read_csv(rawdata_path)
    features = data.drop('two_year_recid', axis=1)
    labels = data['two_year_recid'].values

    # Preprocess features
    numeric_features = features.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = features.select_dtypes(exclude=[np.number]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features),
            ('cat', OneHotEncoder(), categorical_features)
        ]
    )
    features = preprocessor.fit_transform(features)
    if isinstance(features, csr_matrix):
        features = features.toarray()
    for i in range(3, 9):  # 3~8，
        count = np.sum(features[:, i] == 0)
        col_name = preprocessor.get_feature_names_out()[i]
        print(f"Column {i} ({col_name}): {count} samples have value 1")
    print("==================================================")

    original_ages = data['age'].values
    standardized_ages = features[:, 0]
    for i in range(10):
        print(f"Original Age: {original_ages[i]}, Standardized Age: {standardized_ages[i]}")
    print("=" * 50)

    encoded_feature_names = preprocessor.get_feature_names_out()
    sex_columns = [idx for idx, col in enumerate(encoded_feature_names) if "sex_" in col]
    race_columns = [idx for idx, col in enumerate(encoded_feature_names) if "race_" in col]

    for i, name in enumerate(encoded_feature_names):
        col = features[:, i]
        ones = np.sum(col == 1)
        zeros = np.sum(col == 0)
    print("=" * 70)

    print(f"Sex corresponds to encoded columns: {sex_columns}")
    print(f"Race corresponds to encoded columns: {race_columns}")

    num_classes = len(np.unique(labels))
    X, y, statistic = separate_data((features, labels), num_clients, num_classes,
                                    niid, balance, partition, class_per_client=2)
    # train_data, test_data = split_data(X, y)

    train_data, valid_data, test_data = split_data(X, y)

    for client in range(num_clients):
        train_X, train_y = train_data[client]
        test_X, test_y = test_data[client]

        train_unique, train_counts = np.unique(train_y, return_counts=True)
        test_unique, test_counts = np.unique(test_y, return_counts=True)

        print(
            f"Client {client}\t Training Size: {len(train_X)}\t Training Labels: {list(zip(train_unique, train_counts))}")
        print(f"\t\t Testing Size: {len(test_X)}\t Testing Labels: {list(zip(test_unique, test_counts))}")
        print("-" * 50)

        white_column = [idx for idx, col in enumerate(encoded_feature_names) if "race_White" in col]
        print(f"White corresponds to column: {white_column}")

    save_file(os.path.join(dir_path, "config.json"),
              os.path.join(dir_path, "train/"),
              os.path.join(dir_path, "valid/"),
              os.path.join(dir_path, "test/"),
              train_data, valid_data,test_data, num_clients, num_classes,
              statistic, niid, balance, partition)

if __name__ == "__main__":
    niid = True if sys.argv[1] == "noniid" else False
    balance = True if sys.argv[2] == "balance" else False
    partition = sys.argv[3] if sys.argv[3] != "-" else None

    generate_TabularDataset(dir_path, num_clients, niid, balance, partition)
