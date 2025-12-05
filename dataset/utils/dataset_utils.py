
import os
import ujson
import numpy as np
import gc
from sklearn.model_selection import train_test_split
batch_size = 10
train_ratio = 0.7 # merge original training set and test set, then split it manually.
alpha = 10 # for Dirichlet distribution
def check(config_path, train_path, test_path, num_clients, niid=False, 
        balance=True, partition=None):
    # check existing dataset
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = ujson.load(f)
        if config['num_clients'] == num_clients and \
            config['non_iid'] == niid and \
            config['balance'] == balance and \
            config['partition'] == partition and \
            config['alpha'] == alpha and \
            config['batch_size'] == batch_size:
            print("\nDataset already generated.\n")
            return True

    dir_path = os.path.dirname(train_path)
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)
    dir_path = os.path.dirname(test_path)
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)

    return False





def separate_data(data, num_clients, num_classes, niid=False, balance=False, partition=None, class_per_client=None):
    X = [[] for _ in range(num_clients)]
    y = [[] for _ in range(num_clients)]
    statistic = [[] for _ in range(num_clients)]

    dataset_content, dataset_label = data
    # guarantee that each client must have at least one batch of data for testing.
    least_samples = int(min(batch_size / (1-train_ratio), len(dataset_label) / num_clients / 2))

    dataidx_map = {}

    if not niid:
        partition = 'pat'
        class_per_client = num_classes

    if partition == 'pat':
        idxs = np.array(range(len(dataset_label)))
        idx_for_each_class = []
        for i in range(num_classes):
            idx_for_each_class.append(idxs[dataset_label == i])

        class_num_per_client = [class_per_client for _ in range(num_clients)]
        for i in range(num_classes):
            selected_clients = []
            for client in range(num_clients):
                if class_num_per_client[client] > 0:
                    selected_clients.append(client)
            selected_clients = selected_clients[:int(np.ceil((num_clients/num_classes)*class_per_client))]

            num_all_samples = len(idx_for_each_class[i])
            num_selected_clients = len(selected_clients)
            num_per = num_all_samples / num_selected_clients
            if balance:
                num_samples = [int(num_per) for _ in range(num_selected_clients-1)]
            else:
                num_samples = np.random.randint(max(num_per/10, least_samples/num_classes), num_per, num_selected_clients-1).tolist()
            num_samples.append(num_all_samples-sum(num_samples))

            idx = 0
            for client, num_sample in zip(selected_clients, num_samples):
                if client not in dataidx_map.keys():
                    dataidx_map[client] = idx_for_each_class[i][idx:idx+num_sample]
                else:
                    dataidx_map[client] = np.append(dataidx_map[client], idx_for_each_class[i][idx:idx+num_sample], axis=0)
                idx += num_sample
                class_num_per_client[client] -= 1

    elif partition == "dir":

        min_size = 0
        K = num_classes
        N = len(dataset_label)

        try_cnt = 1
        while min_size < least_samples:
            if try_cnt > 1:
                print(f'Client data size does not meet the minimum requirement {least_samples}. Try allocating again for the {try_cnt}-th time.')

            idx_batch = [[] for _ in range(num_clients)]
            for k in range(K):
                idx_k = np.where(dataset_label == k)[0]
                np.random.shuffle(idx_k)
                proportions = np.random.dirichlet(np.repeat(alpha, num_clients))
                proportions = np.array([p*(len(idx_j)<N/num_clients) for p,idx_j in zip(proportions,idx_batch)])
                proportions = proportions/proportions.sum()
                proportions = (np.cumsum(proportions)*len(idx_k)).astype(int)[:-1]
                idx_batch = [idx_j + idx.tolist() for idx_j,idx in zip(idx_batch,np.split(idx_k,proportions))]
                min_size = min([len(idx_j) for idx_j in idx_batch])
            try_cnt += 1

        for j in range(num_clients):
            dataidx_map[j] = idx_batch[j]
    else:
        raise NotImplementedError

    # assign data
    for client in range(num_clients):
        idxs = dataidx_map[client]
        X[client] = dataset_content[idxs]
        y[client] = dataset_label[idxs]

        for i in np.unique(y[client]):
            statistic[client].append((int(i), int(sum(y[client]==i))))


    del data
    # gc.collect()

    female_col = 64
    male_col = 65
    for client in range(num_clients):
        idxs = dataidx_map[client]
        X[client] = dataset_content[idxs]
        y[client] = dataset_label[idxs]

        for i in np.unique(y[client]):
            statistic[client].append((int(i), int(sum(y[client] == i))))
        client_X = X[client]
        if isinstance(client_X, np.ndarray) and client_X.shape[1] > max(female_col, male_col):
            female_count = int(np.sum(client_X[:, female_col]))
            male_count = int(np.sum(client_X[:, male_col]))
            print(f"Client {client}\t Size of data: {len(X[client])}\t Labels: ", np.unique(y[client]))
            print(f"\t\t Samples of labels: {[i for i in statistic[client]]}")
            print(f"\t\t Gender count: Female = {female_count}, Male = {male_count}")
        else:
            print(f"Client {client}\t [Skipped gender count: data shape invalid]")
        print("-" * 50)

    for client in range(num_clients):
        print(f"Client {client}\t Size of data: {len(X[client])}\t Labels: ", np.unique(y[client]))
        print(f"\t\t Samples of labels: ", [i for i in statistic[client]])
        print("-" * 50)

    return X, y, statistic


def split_data(X, y):
    # Split dataset
    train_data, test_data, valid_data = [], [], []
    num_samples = {'train': [], 'test': [], 'valid': []}

    for i in range(len(y)):
        #  train  test+valid
        X_train, X_tmp, y_train, y_tmp = train_test_split(
            X[i], y[i], train_size=train_ratio, shuffle=True)

        #  X_tmp  2/3:test + 1/3:valid
        split_point = int(len(y_tmp) * (1 / 3))


        # #
        X_valid,X_test = X_tmp[:split_point], X_tmp[split_point:]
        y_valid ,y_test= y_tmp[:split_point], y_tmp[split_point:]


        # # #
        # X_test, X_valid = X_tmp[:split_point], X_tmp[split_point:]
        # y_test, y_valid = y_tmp[:split_point], y_tmp[split_point:]


        train_data.append({'x': X_train, 'y': y_train})
        test_data.append({'x': X_test, 'y': y_test})
        valid_data.append({'x': X_valid, 'y': y_valid})


        num_samples['train'].append(len(y_train))
        num_samples['test'].append(len(y_test))
        num_samples['valid'].append(len(y_valid))

    print("Total number of samples:", sum(num_samples['train'] + num_samples['valid'] + num_samples['test']))
    print("The number of train samples:", num_samples['train'])
    print("The number of test samples:", num_samples['test'])
    print("The number of valid samples:", num_samples['valid'])
    print()

    del X, y
    return train_data, valid_data, test_data

#
def save_file(config_path, train_path, valid_path, test_path,
              train_data, valid_data, test_data,
              num_clients, num_classes, statistic, niid=False, balance=True, partition=None):

#
# def save_file(config_path, train_path, test_path,  train_data, test_data,num_clients,
#                 num_classes, statistic, niid=False, balance=True, partition=None):
    config = {
        'num_clients': num_clients, 
        'num_classes': num_classes, 
        'non_iid': niid, 
        'balance': balance, 
        'partition': partition, 
        'Size of samples for labels in clients': statistic, 
        'alpha': alpha, 
        'batch_size': batch_size, 
    }

    # gc.collect()
    print("Saving to disk.\n")

    for idx, train_dict in enumerate(train_data):
        with open(train_path + str(idx) + '.npz', 'wb') as f:
            np.savez_compressed(f, data=train_dict)
    for idx, test_dict in enumerate(test_data):
        with open(test_path + str(idx) + '.npz', 'wb') as f:
            np.savez_compressed(f, data=test_dict)
    for idx, valid_dict in enumerate(valid_data):
        with open(valid_path + str(idx) + '.npz', 'wb') as f:
            np.savez_compressed(f, data=valid_dict)

    # for idx, vaild_dict in enumerate(vaild_data):
    #     with open(vaild_path + str(idx) + '.npz', 'wb') as f:
    #         np.savez_compressed(f, data=vaild_dict)
    with open(config_path, 'w') as f:
        ujson.dump(config, f)

    print("Finish generating dataset.\n")
