import numpy as np
import time
import torch
from sklearn.mixture import GaussianMixture
from torch.utils.data import DataLoader, TensorDataset
from TailorFed.system.flcore.clients.clientbase import Client
from TailorFed.system.utils.data_utils import read_client_data
from TailorFed.system.utils.ALA import ALA
from TailorFed.system.utils.data_utils import read_client_data
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.preprocessing import LabelEncoder
from sklearn.mixture import GaussianMixture
import pandas as pd
from sklearn.naive_bayes import GaussianNB
from collections import Counter
import numpy as np
import torch
from scipy.spatial.distance import mahalanobis
import torch
import torch.nn as nn
import torch.nn.functional as F

class clientTailorFed(Client):
    def __init__(self, args, id, train_samples, test_samples, vaild_samples,**kwargs):
        super().__init__(args, id, train_samples, test_samples,vaild_samples, **kwargs)
        self.eta = args.eta
        self.rand_percent = args.rand_percent
        self.layer_idx = args.layer_idx
        self.device = self.device
        train_data = read_client_data(self.dataset, self.id, is_train=True)
        self.train_features = np.array([item[0].numpy() for item in train_data])
        self.train_labels = np.array([item[1].numpy() for item in train_data])
        print(f"Client {self.id} has {len(self.train_labels)} training samples.")
        self.ALA = ALA(self.id, self.loss, train_data, self.batch_size,
                       self.rand_percent, self.layer_idx, self.eta, self.device)
        self.flatten_outputs = []
        self.sample_indices = []
        train_data = read_client_data(self.dataset, self.id, is_train=True)
        self.train_features = np.array([item[0].numpy() for item in train_data])
        self.train_labels = np.array([item[1].numpy() for item in train_data])
        label_counts = Counter(self.train_labels)
        total_samples = len(self.train_labels)
        self.minority_labels = [label for label, count in label_counts.items()
                                if count / total_samples < 0.1]
        print(f"Client {self.id} - Minority labels identified: {self.minority_labels}")
    def save_flatten_output(self, module, input, output):
        self.flatten_outputs.append(output.detach().cpu().numpy())
        self.sample_indices.append(input[0].detach().cpu().numpy())
    def load_updated_train_data(self):
        dataset = TensorDataset(torch.tensor(self.train_features), torch.tensor(self.train_labels))
        return DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
    def save_flatten_output(self, module, input, output):
        self.flatten_outputs.append(output.detach().cpu().numpy())
    def train(self, epoch_num):
        a=epoch_num
        trainloader = self.load_updated_train_data()
        total_train_samples = sum(len(batch[0]) for batch in trainloader)
        self.model.train()
        start_time = time.time()
        max_local_epochs = self.local_epochs
        if self.train_slow:
            max_local_epochs = np.random.randint(1, max_local_epochs // 2)
        self.minority_count = 0
        self.sensitive_count = 0
        special_epochs = set(range(1, 100))
        all_sensitive_features = []
        def compute_mmd_loss(x, y, sigma=1.0):
            def gaussian_kernel(a, b):
                dist = torch.cdist(a, b, p=2) ** 2
                return torch.exp(-dist / (2 * sigma ** 2))
            K_xx = gaussian_kernel(x, x).mean()
            K_yy = gaussian_kernel(y, y).mean()
            K_xy = gaussian_kernel(x, y).mean()
            return K_xx + K_yy - 2 * K_xy
        for epoch in range(self.local_epochs):
            for i, (x, y) in enumerate(trainloader):
                x = x.to(self.device)
                y = y.to(self.device)
                original_input_features = x.cpu().numpy()
                penultimate_features = self.model.fc1(x)
                penultimate_features = self.model.relu(penultimate_features)
                penultimate_features = self.model.fc2(penultimate_features)
                penultimate_features = self.model.relu2(penultimate_features)
                output = self.model(x)
                if a in special_epochs:
                    with torch.no_grad():
                        x_np = x.cpu().numpy()
                        female_mask = x_np[:, 64] == 1
                        # female_mask = x_np[:, 63] == 0  #
                        # female_mask = (x_np[:, 0] < -0.2)  #35years
                        # female_mask = x_np[:, 63] == 0
                        # compas
                        # female_mask = x_np[:, 3] == 1
                        # female_mask = x_np[:, 7] == 1
                        sensitive_features = original_input_features[female_mask]
                        all_sensitive_features.extend(sensitive_features)
                        sensitive_mask = torch.tensor(female_mask, dtype=torch.bool, device=self.device)
                    total_count = len(y)
                    sensitive_count = sensitive_mask.sum().item()
                    majority_count = total_count - sensitive_count
                    weights = torch.ones_like(y, dtype=torch.float).to(self.device)
                    if sensitive_count > 0 and majority_count > 0:
                        weights[sensitive_mask] = majority_count /  total_count
                        weights[~sensitive_mask] = sensitive_count / total_count
                    else:
                        weights = torch.ones_like(y, dtype=torch.float).to(self.device)
                    z_sensitive = penultimate_features[sensitive_mask] if torch.sum(sensitive_mask) > 0 else None
                    z_majority = penultimate_features[~sensitive_mask] if torch.sum(~sensitive_mask) > 0 else None
                    if z_sensitive is not None and z_majority is not None and len(z_sensitive) > 1 and len(
                                z_majority) > 1:
                        contrastive_loss_value = compute_mmd_loss(z_sensitive, z_majority, sigma=1.0)
                        lambda_ntxent = 0.1 #all 0.5 for noniid  iid1.0 race
                    else:
                        contrastive_loss_value = 0.0
                        lambda_ntxent = 0.0
                else:
                    weights = torch.ones_like(y, dtype=torch.float).to(self.device)
                    contrastive_loss_value = 0.0
                    lambda_ntxent = 0.0
                loss = (self.loss(output, y) * weights).mean() + lambda_ntxent * contrastive_loss_value
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
            #
            # if i == len(trainloader) - 1:
            #     with torch.no_grad():
            #         self.analyze_sensitive_groups(x)
        output_message = (
            f"Client {self.id} - Number of minority samples: {self.sensitive_count}\n"
            f"Client {self.id} - Sensitive features: {all_sensitive_features}"
        )
        return output_message
    def map_to_2d(self, features):
        from sklearn.decomposition import PCA
        pca = PCA(n_components=2)
        return torch.tensor(pca.fit_transform(features.cpu().numpy()), device=self.device)
        if self.learning_rate_decay:
            self.learning_rate_scheduler.step()
        self.train_time_cost['num_rounds'] += 1
        self.train_time_cost['total_cost'] += time.time() - start_time
        return output_message
    def local_initialization(self, received_global_model):
        self.ALA.adaptive_local_aggregation(received_global_model, self.model)




