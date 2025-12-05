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
dir_path = "/TailorFed/dataset/adultDataset/"
# Allocate data to users
def generate_TabularDataset(dir_path, num_clients, niid, balance, partition):
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)

    # Setup directory for train/test data
    config_path = os.path.join(dir_path, "config.json")
    train_path = os.path.join(dir_path, "train/")
    test_path = os.path.join(dir_path, "test/")
    valid_path = os.path.join(dir_path, "valid/")


    for path in [train_path, test_path, valid_path]:
        if not os.path.exists(path):
            os.makedirs(path)

    # if check(config_path, train_path, test_path, num_clients, niid, balance, partition):
    #     return

    # Load your tabular data from CSV
    rawdata_path = os.path.join(dir_path, "rawdata", "data.csv")
    data = pd.read_csv(rawdata_path)
    features = data.drop('income', axis=1)
    labels = data['income'].values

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
    unique_labels, counts = np.unique(labels, return_counts=True)
    print(f'Unique labels in the dataset: {unique_labels}')
    print(f'Counts of each label: {counts}')
    num_classes = len(np.unique(labels))
    print(f'Number of classes: {num_classes}')
    X, y, statistic = separate_data((features, labels), num_clients, num_classes,
                                    niid, balance, partition, class_per_client=2)
    # train_data, test_data = split_data(X, y)
    train_data, valid_data, test_data = split_data(X, y)
    encoded_feature_names = preprocessor.get_feature_names_out()
    for i, name in enumerate(encoded_feature_names):
        if "sex" in name:
            print(f"列 {i}: {name}")

    for client in range(num_clients):
        train_X, train_y = train_data[client]
        test_X, test_y = test_data[client]

        train_unique, train_counts = np.unique(train_y, return_counts=True)
        test_unique, test_counts = np.unique(test_y, return_counts=True)

        print(
            f"Client {client}\t Training Size: {len(train_X)}\t Training Labels: {list(zip(train_unique, train_counts))}")
        print(f"\t\t Testing Size: {len(test_X)}\t Testing Labels: {list(zip(test_unique, test_counts))}")
        print("-" * 50)

    # save_file(config_path, train_path, test_path, train_data, test_data, num_clients, num_classes,
    #           statistic, niid, balance, partition)

    save_file(config_path, train_path, valid_path, test_path,
              train_data, valid_data, test_data,
              num_clients, num_classes, statistic, niid, balance, partition)

if __name__ == "__main__":
    niid = True if sys.argv[1] == "noniid" else False
    balance = True if sys.argv[2] == "balance" else False
    partition = sys.argv[3] if sys.argv[3] != "-" else None

    generate_TabularDataset(dir_path, num_clients, niid, balance, partition)


