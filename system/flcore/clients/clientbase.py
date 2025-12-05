import sys
sys.path.append('/anoys/TailorFed/system/')
import copy
import torch
import torch.nn as nn
import numpy as np
import os
from torch.utils.data import DataLoader
from sklearn.preprocessing import label_binarize
from sklearn import metrics
from TailorFed.system.utils.data_utils import read_client_data
class Client(object):
    def __init__(self, args, id, train_samples, test_samples,vaild_samples, **kwargs):
        torch.manual_seed(0)
        self.model = copy.deepcopy(args.model)
        self.algorithm = args.algorithm
        self.dataset = args.dataset
        self.device = args.device
        self.id = id  # integer
        self.save_folder_name = args.save_folder_name

        self.num_classes = args.num_classes
        self.train_samples = train_samples
        self.test_samples = test_samples
        self.vaild_samples = vaild_samples
        self.batch_size = args.batch_size
        self.learning_rate = args.local_learning_rate
        self.local_epochs = args.local_epochs

        # check BatchNorm
        self.has_BatchNorm = False
        for layer in self.model.children():
            if isinstance(layer, nn.BatchNorm2d):
                self.has_BatchNorm = True
                break

        self.train_slow = kwargs['train_slow']
        self.send_slow = kwargs['send_slow']
        self.train_time_cost = {'num_rounds': 0, 'total_cost': 0.0}
        self.send_time_cost = {'num_rounds': 0, 'total_cost': 0.0}

        self.privacy = args.privacy
        self.dp_sigma = args.dp_sigma

        self.loss = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=self.learning_rate)
        self.learning_rate_scheduler = torch.optim.lr_scheduler.ExponentialLR(
            optimizer=self.optimizer,
            gamma=args.learning_rate_decay_gamma
        )
        self.learning_rate_decay = args.learning_rate_decay
    def load_train_data(self, batch_size=None):
        if batch_size is None:
            batch_size = self.batch_size
        train_data = read_client_data(self.dataset, self.id, is_train=True)
        return DataLoader(train_data, batch_size, drop_last=True, shuffle=True)
    def load_test_data(self, batch_size=None):
        if batch_size is None:
            batch_size = self.batch_size
        test_data = read_client_data(self.dataset, self.id, is_train=False)
        return DataLoader(test_data, batch_size, drop_last=False, shuffle=True)
    def load_vaild_data(self, batch_size=None):
        if batch_size is None:
            batch_size = self.batch_size
        vaild_data = read_client_data(self.dataset, self.id, is_valid=True)
        return DataLoader(vaild_data, batch_size, drop_last=False, shuffle=True)
    def set_parameters(self, model):
        for new_param, old_param in zip(model.parameters(), self.model.parameters()):
            old_param.data = new_param.data.clone()
    def clone_model(self, model, target):
        for param, target_param in zip(model.parameters(), target.parameters()):
            target_param.data = param.data.clone()
            # target_param.grad = param.grad.clone()
    def update_parameters(self, model, new_params):
        for param, new_param in zip(model.parameters(), new_params):
            param.data = new_param.data.clone()
    def test_metrics(self):
        testloaderfull = self.load_test_data()
        self.model.eval()
        test_acc = 0
        test_num = 0
        y_prob = []
        y_true = []
        male_actual_labels = []
        male_predicted_labels = []
        female_actual_labels = []
        female_predicted_labels = []
        race_major_actual_labels = []
        race_major_predicted_labels = []
        race_minor_actual_labels = []
        race_minor_predicted_labels = []
        with torch.no_grad():
            for x, y in testloaderfull:
                if type(x) == type([]):
                    x[0] = x[0].to(self.device)
                else:
                    x = x.to(self.device)
                y = y.to(self.device)
                output = self.model(x)
                test_acc += (torch.sum(torch.argmax(output, dim=1) == y)).item()
                test_num += y.shape[0]
                preds = torch.argmax(output, dim=1)
                # # # #comapse
                # gender = x[:, 3].cpu().numpy()
                # race = x[:, 5].cpu().numpy()
                # y = y.cpu().numpy()
                # preds = preds.cpu().numpy()
                # race_major_actual_labels.extend(y[race == 0])
                # race_major_predicted_labels.extend(preds[race == 0])
                # race_minor_actual_labels.extend(y[race == 1])
                # race_minor_predicted_labels.extend(preds[race == 1])
                # male_actual_labels.extend(y[gender == 0])
                # male_predicted_labels.extend(preds[gender == 0])
                # female_actual_labels.extend(y[gender == 1])
                # female_predicted_labels.extend(preds[gender == 1])
                ######adultdataset
                gender = x[:, 64].cpu().numpy()
                race = x[:, 63].cpu().numpy()
                y = y.cpu().numpy()
                preds = preds.cpu().numpy()
                male_actual_labels.extend(y[gender == 0])
                male_predicted_labels.extend(preds[gender == 0])
                female_actual_labels.extend(y[gender == 1])
                female_predicted_labels.extend(preds[gender == 1])
                # gender = x[:, 0].cpu().numpy()
                # race = x[:, 63].cpu().numpy()
                # y = y.cpu().numpy()
                # preds = preds.cpu().numpy()
                # male_actual_labels.extend(y[gender > -0.2])
                # male_predicted_labels.extend(preds[gender > -0.2])  ###35
                # female_actual_labels.extend(y[gender < -0.2])
                # female_predicted_labels.extend(preds[gender < -0.2]
                # #
                # male_actual_labels.extend(y[gender > 0.3])
                # male_predicted_labels.extend(preds[gender > 0.3])
                # female_actual_labels.extend(y[gender < 0.3])
                # female_predicted_labels.extend(preds[gender < 0.3])
                #
                race_major_actual_labels.extend(y[race == 1])
                race_major_predicted_labels.extend(preds[race == 1])
                race_minor_actual_labels.extend(y[race == 0])
                race_minor_predicted_labels.extend(preds[race == 0])
                y_prob.append(output.detach().cpu().numpy())
                nc = self.num_classes
                if self.num_classes == 2:
                    nc += 1
                lb = label_binarize(y, classes=np.arange(nc))
                if self.num_classes == 2:
                    lb = lb[:, :2]
                y_true.append(lb)
        y_prob = np.concatenate(y_prob, axis=0)
        y_true = np.concatenate(y_true, axis=0)
        auc = metrics.roc_auc_score(y_true, y_prob, average='micro')
        male_actual_labels = np.array(male_actual_labels)
        male_predicted_labels = np.array(male_predicted_labels)
        female_actual_labels = np.array(female_actual_labels)
        female_predicted_labels = np.array(female_predicted_labels)
        male_tpr = np.sum((male_actual_labels == 1) & (male_predicted_labels == 1)) / (
                np.sum(male_actual_labels == 1) + 1e-10)
        female_tpr = np.sum((female_actual_labels == 1) & (female_predicted_labels == 1)) / (
                np.sum(female_actual_labels == 1) + 1e-10)
        male_fpr = np.sum((male_actual_labels == 0) & (male_predicted_labels == 1)) / (
                np.sum(male_actual_labels == 0) + 1e-10)
        female_fpr = np.sum((female_actual_labels == 0) & (female_predicted_labels == 1)) / (
                np.sum(female_actual_labels == 0) + 1e-10)
        male_positive_rate = np.sum(male_predicted_labels == 1) / len(male_predicted_labels)
        female_positive_rate = np.sum(female_predicted_labels == 1) / len(female_predicted_labels)
        spd_gender = abs(male_positive_rate - female_positive_rate)
        aod_gender =  abs(0.5 * ((male_tpr - female_tpr) + (male_fpr - female_fpr)))
        eod_gender = abs(male_tpr - female_tpr)
        race_major_actual_labels = np.array(race_major_actual_labels)
        race_major_predicted_labels = np.array(race_major_predicted_labels)
        race_minor_actual_labels = np.array(race_minor_actual_labels)
        race_minor_predicted_labels = np.array(race_minor_predicted_labels)
        race_major_tpr = np.sum((race_major_actual_labels == 1) & (race_major_predicted_labels == 1)) / (
                np.sum(race_major_actual_labels == 1) + 1e-10)
        race_minor_tpr = np.sum((race_minor_actual_labels == 1) & (race_minor_predicted_labels == 1)) / (
                np.sum(race_minor_actual_labels == 1) + 1e-10)
        race_major_fpr = np.sum((race_major_actual_labels == 0) & (race_major_predicted_labels == 1)) / (
                np.sum(race_major_actual_labels == 0) + 1e-10)
        race_minor_fpr = np.sum((race_minor_actual_labels == 0) & (race_minor_predicted_labels == 1)) / (
                np.sum(race_minor_actual_labels == 0) + 1e-10)
        race_major_positive_rate = np.sum(race_major_predicted_labels == 1) / len(race_major_predicted_labels)
        race_minor_positive_rate = np.sum(race_minor_predicted_labels == 1) / len(race_minor_predicted_labels)
        spd_race = abs(race_major_positive_rate - race_minor_positive_rate)
        aod_race =  abs(0.5 * ((race_major_tpr - race_minor_tpr) + (race_major_fpr - race_minor_fpr)))
        eod_race = abs(race_major_tpr - race_minor_tpr)
        overall_positive_rate = np.sum(np.concatenate([male_predicted_labels, female_predicted_labels]) == 1) / \
                                (len(male_predicted_labels) + len(female_predicted_labels))
        dp_dis_gender = max(abs(male_positive_rate - overall_positive_rate),
                            abs(female_positive_rate - overall_positive_rate))
        overall_positive_rate_race = np.sum(
            np.concatenate([race_major_predicted_labels, race_minor_predicted_labels]) == 1) / \
                                     (len(race_major_predicted_labels) + len(race_minor_predicted_labels))
        dp_dis_race = max(abs(race_major_positive_rate - overall_positive_rate_race),
                          abs(race_minor_positive_rate - overall_positive_rate_race))
        male_accuracy = np.mean(male_actual_labels == male_predicted_labels)
        female_accuracy = np.mean(female_actual_labels == female_predicted_labels)
        dis_gender = max(male_accuracy, female_accuracy) - min(male_accuracy, female_accuracy)
        race_major_accuracy = np.mean(race_major_actual_labels == race_major_predicted_labels)
        race_minor_accuracy = np.mean(race_minor_actual_labels == race_minor_predicted_labels)
        dis_race = max(race_major_accuracy, race_minor_accuracy) - min(race_major_accuracy, race_minor_accuracy)
        return test_acc, test_num, auc, eod_gender, spd_gender, aod_gender, eod_race, spd_race, aod_race, dp_dis_gender, dp_dis_race, dis_gender, dis_race


    def vaild_metrics(self):
        vaildloaderfull = self.load_vaild_data()
        self.model.eval()

        vaild_acc = 0
        vaild_num = 0
        y_prob = []
        y_true = []
        male_actual_labels = []
        male_predicted_labels = []
        female_actual_labels = []
        female_predicted_labels = []
        race_major_actual_labels = []  #
        race_major_predicted_labels = []  #
        race_minor_actual_labels = []  #
        race_minor_predicted_labels = []  #
        with torch.no_grad():
            for x, y in vaildloaderfull:
                if type(x) == type([]):
                    x[0] = x[0].to(self.device)
                else:
                    x = x.to(self.device)
                y = y.to(self.device)
                output = self.model(x)
                vaild_acc += (torch.sum(torch.argmax(output, dim=1) == y)).item()
                vaild_num += y.shape[0]
                preds = torch.argmax(output, dim=1)
                #
                # # # #comapse
                # gender = x[:, 3].cpu().numpy()  #
                # race = x[:, 7].cpu().numpy()  #
                # y = y.cpu().numpy()
                # preds = preds.cpu().numpy()
                # race_major_actual_labels.extend(y[race == 0])
                # race_major_predicted_labels.extend(preds[race == 0])
                # race_minor_actual_labels.extend(y[race == 1])
                # race_minor_predicted_labels.extend(preds[race == 1])
                #
                # male_actual_labels.extend(y[gender == 0])
                # male_predicted_labels.extend(preds[gender == 0])
                # female_predicted_labels.extend(preds[gender == 1])
                # female_actual_labels.extend(y[gender == 1])

                # ######adultdataset
                gender = x[:, 64].cpu().numpy()  #
                race = x[:, 63].cpu().numpy()  #
                y = y.cpu().numpy()
                preds = preds.cpu().numpy()

                male_actual_labels.extend(y[gender == 0])
                male_predicted_labels.extend(preds[gender == 0])
                female_actual_labels.extend(y[gender == 1])
                female_predicted_labels.extend(preds[gender == 1])
                # gender = x[:, 0].cpu().numpy()
                # race = x[:, 63].cpu().numpy()
                # y = y.cpu().numpy()
                # preds = preds.cpu().numpy()
                # male_actual_labels.extend(y[gender > -0.2])
                # male_predicted_labels.extend(preds[gender > -0.2])  ###35
                # female_actual_labels.extend(y[gender < -0.2])
                # female_predicted_labels.extend(preds[gender < -0.2])
                # #
                # male_actual_labels.extend(y[gender > 0.3])
                # male_predicted_labels.extend(preds[gender > 0.3])
                # female_actual_labels.extend(y[gender < 0.3])
                # female_predicted_labels.extend(preds[gender < 0.3])
                race_major_actual_labels.extend(y[race == 1])
                race_major_predicted_labels.extend(preds[race == 1])
                race_minor_actual_labels.extend(y[race == 0])
                race_minor_predicted_labels.extend(preds[race == 0])
                y_prob.append(output.detach().cpu().numpy())
                nc = self.num_classes
                if self.num_classes == 2:
                    nc += 1
                lb = label_binarize(y, classes=np.arange(nc))
                if self.num_classes == 2:
                    lb = lb[:, :2]
                y_true.append(lb)
        y_prob = np.concatenate(y_prob, axis=0)
        y_true = np.concatenate(y_true, axis=0)
        auc = metrics.roc_auc_score(y_true, y_prob, average='micro')
        #  True Positive Rate (TPR) EOD for gender
        male_actual_labels = np.array(male_actual_labels)
        male_predicted_labels = np.array(male_predicted_labels)
        female_actual_labels = np.array(female_actual_labels)
        female_predicted_labels = np.array(female_predicted_labels)
        male_tpr = np.sum((male_actual_labels == 1) & (male_predicted_labels == 1)) / (
                np.sum(male_actual_labels == 1) + 1e-10)
        female_tpr = np.sum((female_actual_labels == 1) & (female_predicted_labels == 1)) / (
                np.sum(female_actual_labels == 1) + 1e-10)
        #  False Positive Rate (FPR) for gender
        male_fpr = np.sum((male_actual_labels == 0) & (male_predicted_labels == 1)) / (
                np.sum(male_actual_labels == 0) + 1e-10)
        female_fpr = np.sum((female_actual_labels == 0) & (female_predicted_labels == 1)) / (
                np.sum(female_actual_labels == 0) + 1e-10)
        #  SPD, AOD, EOD for gender
        male_positive_rate = np.sum(male_predicted_labels == 1) / len(male_predicted_labels)
        female_positive_rate = np.sum(female_predicted_labels == 1) / len(female_predicted_labels)
        spd_gender = abs(male_positive_rate - female_positive_rate)
        aod_gender =  abs(0.5 * ((male_tpr - female_tpr) + (male_fpr - female_fpr)))
        eod_gender = abs(male_tpr - female_tpr)
        #  TPR, FPR, SPD, AOD, EOD for race
        race_major_actual_labels = np.array(race_major_actual_labels)
        race_major_predicted_labels = np.array(race_major_predicted_labels)
        race_minor_actual_labels = np.array(race_minor_actual_labels)
        race_minor_predicted_labels = np.array(race_minor_predicted_labels)
        race_major_tpr = np.sum((race_major_actual_labels == 1) & (race_major_predicted_labels == 1)) / (
                np.sum(race_major_actual_labels == 1) + 1e-10)
        race_minor_tpr = np.sum((race_minor_actual_labels == 1) & (race_minor_predicted_labels == 1)) / (
                np.sum(race_minor_actual_labels == 1) + 1e-10)
        race_major_fpr = np.sum((race_major_actual_labels == 0) & (race_major_predicted_labels == 1)) / (
                np.sum(race_major_actual_labels == 0) + 1e-10)
        race_minor_fpr = np.sum((race_minor_actual_labels == 0) & (race_minor_predicted_labels == 1)) / (
                np.sum(race_minor_actual_labels == 0) + 1e-10)
        race_major_positive_rate = np.sum(race_major_predicted_labels == 1) / len(race_major_predicted_labels)
        race_minor_positive_rate = np.sum(race_minor_predicted_labels == 1) / len(race_minor_predicted_labels)
        spd_race = abs(race_major_positive_rate - race_minor_positive_rate)
        aod_race =  abs(0.5 * ((race_major_tpr - race_minor_tpr) + (race_major_fpr - race_minor_fpr)))
        eod_race = abs(race_major_tpr - race_minor_tpr)
        overall_positive_rate = np.sum(np.concatenate([male_predicted_labels, female_predicted_labels]) == 1) / \
                                (len(male_predicted_labels) + len(female_predicted_labels))
        dp_dis_gender = max(abs(male_positive_rate - overall_positive_rate),
                            abs(female_positive_rate - overall_positive_rate))
        overall_positive_rate_race = np.sum(
            np.concatenate([race_major_predicted_labels, race_minor_predicted_labels]) == 1) / \
                                     (len(race_major_predicted_labels) + len(race_minor_predicted_labels))
        dp_dis_race = max(abs(race_major_positive_rate - overall_positive_rate_race),
                          abs(race_minor_positive_rate - overall_positive_rate_race))
        male_accuracy = np.mean(male_actual_labels == male_predicted_labels)
        female_accuracy = np.mean(female_actual_labels == female_predicted_labels)
        dis_gender = max(male_accuracy, female_accuracy) - min(male_accuracy, female_accuracy)
        race_major_accuracy = np.mean(race_major_actual_labels == race_major_predicted_labels)
        race_minor_accuracy = np.mean(race_minor_actual_labels == race_minor_predicted_labels)
        dis_race = max(race_major_accuracy, race_minor_accuracy) - min(race_major_accuracy, race_minor_accuracy)
        return vaild_acc, vaild_num, auc, eod_gender, spd_gender, aod_gender, eod_race, spd_race, aod_race, dp_dis_gender, dp_dis_race, dis_gender, dis_race
    def train_metrics(self):
        trainloader = self.load_train_data()

        self.model.eval()

        train_num = 0
        losses = 0
        with torch.no_grad():
            for x, y in trainloader:
                if type(x) == type([]):
                    x[0] = x[0].to(self.device)
                else:
                    x = x.to(self.device)
                y = y.to(self.device)
                output = self.model(x)
                loss = self.loss(output, y)
                train_num += y.shape[0]
                losses += loss.item() * y.shape[0]
        # self.model.cpu()
        # self.save_model(self.model, 'model')
        return losses, train_num
    def save_item(self, item, item_name, item_path=None):
        if item_path == None:
            item_path = self.save_folder_name
        if not os.path.exists(item_path):
            os.makedirs(item_path)
        torch.save(item, os.path.join(item_path, "client_" + str(self.id) + "_" + item_name + ".pt"))

    def load_item(self, item_name, item_path=None):
        if item_path == None:
            item_path = self.save_folder_name
        return torch.load(os.path.join(item_path, "client_" + str(self.id) + "_" + item_name + ".pt"))

