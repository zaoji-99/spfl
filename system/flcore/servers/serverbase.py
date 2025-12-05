
import torch
import os
import numpy as np
import h5py
import time
import random
from TailorFed.system.utils.data_utils import read_client_data
from TailorFed.system.utils.dlg import DLG
import copy

class Server(object):
    def __init__(self, args, times):
        # Set up the main attributes
        self.args = args
        self.device = args.device
        self.dataset = args.dataset
        self.num_classes = args.num_classes
        self.global_rounds = args.global_rounds
        self.local_epochs = args.local_epochs
        self.batch_size = args.batch_size
        self.learning_rate = args.local_learning_rate
        self.global_model = copy.deepcopy(args.model)
        self.num_clients = args.num_clients
        self.join_ratio = args.join_ratio
        self.random_join_ratio = args.random_join_ratio
        self.num_join_clients = int(self.num_clients * self.join_ratio)
        self.current_num_join_clients = self.num_join_clients
        self.algorithm = args.algorithm
        self.time_select = args.time_select
        self.goal = args.goal
        self.time_threthold = args.time_threthold
        self.save_folder_name = args.save_folder_name
        self.top_cnt = 100
        self.auto_break = args.auto_break

        self.clients = []
        self.selected_clients = []
        self.train_slow_clients = []
        self.send_slow_clients = []

        self.uploaded_weights = []
        self.uploaded_ids = []
        self.uploaded_models = []

        self.rs_test_acc = []
        self.rs_test_auc = []

        self.rs_vaild_acc = []
        self.rs_vaild_auc = []

        self.rs_train_loss = []

        self.times = times
        self.eval_gap = args.eval_gap
        self.client_drop_rate = args.client_drop_rate
        self.train_slow_rate = args.train_slow_rate
        self.send_slow_rate = args.send_slow_rate

        self.dlg_eval = args.dlg_eval
        self.dlg_gap = args.dlg_gap
        self.batch_num_per_client = args.batch_num_per_client

        self.num_new_clients = args.num_new_clients
        self.new_clients = []
        self.eval_new_clients = False
        self.fine_tuning_epoch_new = args.fine_tuning_epoch_new

    def set_clients(self, clientObj):
        for i, train_slow, send_slow in zip(range(self.num_clients), self.train_slow_clients, self.send_slow_clients):
            train_data = read_client_data(self.dataset, i, is_train=True)
            test_data = read_client_data(self.dataset, i, is_train=False)
            vaild_data = read_client_data(self.dataset, i, is_train=False)

            client = clientObj(self.args,
                               id=i,
                               train_samples=len(train_data),
                               test_samples=len(test_data),
                               vaild_samples=len(vaild_data),
                               train_slow=train_slow,
                               send_slow=send_slow)
            self.clients.append(client)

    # random select slow clients
    def select_slow_clients(self, slow_rate):
        slow_clients = [False for i in range(self.num_clients)]
        idx = [i for i in range(self.num_clients)]
        idx_ = np.random.choice(idx, int(slow_rate * self.num_clients))
        for i in idx_:
            slow_clients[i] = True

        return slow_clients

    def set_slow_clients(self):
        self.train_slow_clients = self.select_slow_clients(
            self.train_slow_rate)
        self.send_slow_clients = self.select_slow_clients(
            self.send_slow_rate)

    def select_clients(self):
        if self.random_join_ratio:
            self.current_num_join_clients = \
            np.random.choice(range(self.num_join_clients, self.num_clients + 1), 1, replace=False)[0]
        else:
            self.current_num_join_clients = self.num_join_clients
        selected_clients = list(np.random.choice(self.clients, self.current_num_join_clients, replace=False))

        return selected_clients

    def send_models(self):
        assert (len(self.clients) > 0)

        for client in self.clients:
            start_time = time.time()

            client.set_parameters(self.global_model)

            client.send_time_cost['num_rounds'] += 1
            client.send_time_cost['total_cost'] += 2 * (time.time() - start_time)

    def receive_models(self):
        assert (len(self.selected_clients) > 0)

        active_clients = random.sample(
            self.selected_clients, int((1 - self.client_drop_rate) * self.current_num_join_clients))

        self.uploaded_ids = []
        self.uploaded_weights = []
        self.uploaded_models = []
        tot_samples = 0
        for client in active_clients:
            try:
                client_time_cost = client.train_time_cost['total_cost'] / client.train_time_cost['num_rounds'] + \
                                   client.send_time_cost['total_cost'] / client.send_time_cost['num_rounds']
            except ZeroDivisionError:
                client_time_cost = 0
            if client_time_cost <= self.time_threthold:
                tot_samples += client.train_samples
                self.uploaded_ids.append(client.id)
                self.uploaded_weights.append(client.train_samples)
                self.uploaded_models.append(client.model)
        for i, w in enumerate(self.uploaded_weights):
            self.uploaded_weights[i] = w / tot_samples



    def aggregate_parameters(self):
        assert (len(self.uploaded_models) > 0)

        self.global_model = copy.deepcopy(self.uploaded_models[0])
        for param in self.global_model.parameters():
            param.data.zero_()

        for w, client_model in zip(self.uploaded_weights, self.uploaded_models):
            self.add_parameters(w, client_model)

    def aggregate_parameters1(self, client_sensitive_counts):
        assert len(self.uploaded_models) > 0

        total_sensitive_count = sum(client_sensitive_counts)
        if total_sensitive_count == 0:
            weights = [1.0 / len(client_sensitive_counts)] * len(client_sensitive_counts)
        else:
            weights = [(1.0 + count / total_sensitive_count) for count in client_sensitive_counts]
            # weights = [( count / total_sensitive_count) for count in client_sensitive_counts]

            weight_sum = sum(weights)
            weights = [w / weight_sum for w in weights]

        self.global_model = copy.deepcopy(self.uploaded_models[0])
        for param in self.global_model.parameters():
            param.data.zero_()

        for w, client_model in zip(weights, self.uploaded_models):
            for server_param, client_param in zip(self.global_model.parameters(), client_model.parameters()):
                server_param.data += client_param.data.clone() * w


    def add_parameters(self, w, client_model):
        for server_param, client_param in zip(self.global_model.parameters(), client_model.parameters()):
            server_param.data += client_param.data.clone() * w

    def save_global_model(self):
        model_path = os.path.join("models", self.dataset)
        if not os.path.exists(model_path):
            os.makedirs(model_path)
        model_path = os.path.join(model_path, self.algorithm + "_server" + ".pt")
        torch.save(self.global_model, model_path)

    def load_model(self):
        model_path = os.path.join("models", self.dataset)
        model_path = os.path.join(model_path, self.algorithm + "_server" + ".pt")
        assert (os.path.exists(model_path))
        self.global_model = torch.load(model_path)

    def model_exists(self):
        model_path = os.path.join("models", self.dataset)
        model_path = os.path.join(model_path, self.algorithm + "_server" + ".pt")
        return os.path.exists(model_path)

    def save_results(self):
        algo = self.dataset + "_" + self.algorithm
        result_path = "../results/"
        if not os.path.exists(result_path):
            os.makedirs(result_path)

        if (len(self.rs_test_acc)):
            algo = algo + "_" + self.goal + "_" + str(self.times)
            file_path = result_path + "{}.h5".format(algo)
            print("File path: " + file_path)

            with h5py.File(file_path, 'w') as hf:
                hf.create_dataset('rs_test_acc', data=self.rs_test_acc)
                hf.create_dataset('rs_test_auc', data=self.rs_test_auc)
                hf.create_dataset('rs_train_loss', data=self.rs_train_loss)
                hf.create_dataset('rs_vaild_acc', data=self.rs_vaild_acc)
                hf.create_dataset('rs_vaild_auc', data=self.rs_vaild_auc)



        if (len(self.rs_vaild_acc)):
            algo = algo + "_" + self.goal + "_" + str(self.times)
            file_path = result_path + "{}.h5".format(algo)
            print("File path: " + file_path)

            with h5py.File(file_path, 'w') as hf:
                hf.create_dataset('rs_vaild_acc', data=self.rs_vaild_acc)
                hf.create_dataset('rs_vaild_auc', data=self.rs_vaild_auc)
                hf.create_dataset('rs_train_loss', data=self.rs_train_loss)



    def save_item(self, item, item_name):
        if not os.path.exists(self.save_folder_name):
            os.makedirs(self.save_folder_name)
        torch.save(item, os.path.join(self.save_folder_name, "server_" + item_name + ".pt"))

    def load_item(self, item_name):
        return torch.load(os.path.join(self.save_folder_name, "server_" + item_name + ".pt"))


    def test_metrics(self):
        num_samples = []
        tot_correct = []
        tot_auc = []
        eod_gender_list = []
        spd_gender_list = []
        aod_gender_list = []
        eod_race_list = []
        spd_race_list = []
        aod_race_list = []
        dp_dis_gender_list = []  # DP-Dis for gender
        dp_dis_race_list = []  # DP-Dis for race
        dis_gender_list = []  # DIS for gender
        dis_race_list = []  # DIS for race

        for c in self.clients:
            # DP-Dis DIS
            ct, ns, auc, eod_gender, spd_gender, aod_gender, eod_race, spd_race, aod_race, dp_dis_gender, dp_dis_race, dis_gender, dis_race = c.test_metrics()
            tot_correct.append(ct * 1.0)
            tot_auc.append(auc * ns)
            num_samples.append(ns)
            eod_gender_list.append(eod_gender)
            spd_gender_list.append(spd_gender)
            aod_gender_list.append(aod_gender)
            eod_race_list.append(eod_race)
            spd_race_list.append(spd_race)
            aod_race_list.append(aod_race)
            dp_dis_gender_list.append(dp_dis_gender)  # DP-Dis (gender)
            dp_dis_race_list.append(dp_dis_race)  # DP-Dis (race)
            dis_gender_list.append(dis_gender)  # DIS (gender)
            dis_race_list.append(dis_race)  # DIS (race)

        ids = [c.id for c in self.clients]

        return ids, num_samples, tot_correct, tot_auc, eod_gender_list, spd_gender_list, aod_gender_list, eod_race_list, spd_race_list, aod_race_list, dp_dis_gender_list, dp_dis_race_list, dis_gender_list, dis_race_list


    def vaild_metrics(self):
        num_samples = []
        tot_correct = []
        tot_auc = []
        eod_gender_list = []
        spd_gender_list = []
        aod_gender_list = []
        eod_race_list = []
        spd_race_list = []
        aod_race_list = []
        dp_dis_gender_list = []  #  DP-Dis for gender
        dp_dis_race_list = []  #  DP-Dis for race
        dis_gender_list = []  #  DIS for gender
        dis_race_list = []  #  DIS for race

        for c in self.clients:
            ct, ns, auc, eod_gender, spd_gender, aod_gender, eod_race, spd_race, aod_race, dp_dis_gender, dp_dis_race, dis_gender, dis_race = c.vaild_metrics()
            tot_correct.append(ct * 1.0)
            tot_auc.append(auc * ns)
            num_samples.append(ns)
            eod_gender_list.append(eod_gender)
            spd_gender_list.append(spd_gender)
            aod_gender_list.append(aod_gender)
            eod_race_list.append(eod_race)
            spd_race_list.append(spd_race)
            aod_race_list.append(aod_race)
            dp_dis_gender_list.append(dp_dis_gender)  #  DP-Dis (gender)
            dp_dis_race_list.append(dp_dis_race)  # DP-Dis (race)
            dis_gender_list.append(dis_gender)  #  DIS (gender)
            dis_race_list.append(dis_race)  # DIS (race)

        ids = [c.id for c in self.clients]

        return ids, num_samples, tot_correct, tot_auc, eod_gender_list, spd_gender_list, aod_gender_list, eod_race_list, spd_race_list, aod_race_list, dp_dis_gender_list, dp_dis_race_list, dis_gender_list, dis_race_list

    def train_metrics(self):
        if self.eval_new_clients and self.num_new_clients > 0:
            return [0], [1], [0]

        num_samples = []

        losses = []
        for c in self.clients:
            cl, ns = c.train_metrics()
            num_samples.append(ns)
            losses.append(cl * 1.0)

        ids = [c.id for c in self.clients]

        return ids, num_samples, losses

    def evaluate(self, acc=None, loss=None):
        stats = self.test_metrics()

        ids, num_samples, tot_correct, tot_auc, eod_gender_list, spd_gender_list, aod_gender_list, eod_race_list, spd_race_list, aod_race_list, dp_dis_gender_list, dp_dis_race_list, dis_gender_list, dis_race_list = stats

        test_acc = sum(tot_correct) * 1.0 / sum(num_samples)
        test_auc = sum(tot_auc) * 1.0 / sum(num_samples)

        avg_eod_gender = np.mean(eod_gender_list)
        avg_spd_gender = np.mean(spd_gender_list)
        avg_aod_gender = np.mean(aod_gender_list)
        avg_dp_dis_gender = np.mean(dp_dis_gender_list)  # DP-Dis (gender)
        avg_dis_gender = np.mean(dis_gender_list)  # DIS (gender)
        avg_eod_race = np.mean(eod_race_list)
        avg_spd_race = np.mean(spd_race_list)
        avg_aod_race = np.mean(aod_race_list)
        avg_dp_dis_race = np.mean(dp_dis_race_list)  # DP-Dis (race)
        avg_dis_race = np.mean(dis_race_list)  # DIS (race)

        if acc is None:
            self.rs_test_acc.append(test_acc)
        else:
            acc.append(test_acc)

        print(f"Averaged Test Accuracy: {test_acc:.4f}")
        print(f"Averaged Test AUC: {test_auc:.4f}")
        print(f"Averaged Gender Equal Opportunity Difference (EOD): {avg_eod_gender:.4f}")
        print(f"Averaged Gender Statistical Parity Difference (SPD): {avg_spd_gender:.4f}")
        print(f"Averaged Gender Average Odds Difference (AOD): {avg_aod_gender:.4f}")
        print(f"Averaged Gender Demographic Parity Disparity (DP-Dis): {avg_dp_dis_gender:.4f}")
        print(f"Averaged Gender Discrepancy (DIS): {avg_dis_gender:.4f}")
        print(f"Averaged Race Equal Opportunity Difference (EOD): {avg_eod_race:.4f}")
        print(f"Averaged Race Statistical Parity Difference (SPD): {avg_spd_race:.4f}")
        print(f"Averaged Race Average Odds Difference (AOD): {avg_aod_race:.4f}")
        print(f"Averaged Race Demographic Parity Disparity (DP-Dis): {avg_dp_dis_race:.4f}")
        print(f"Averaged Race Discrepancy (DIS): {avg_dis_race:.4f}")




    def evaluate2(self, acc=None, loss=None):
        stats = self.vaild_metrics()
        ids, num_samples, tot_correct, tot_auc, eod_gender_list, spd_gender_list, aod_gender_list, eod_race_list, spd_race_list, aod_race_list, dp_dis_gender_list, dp_dis_race_list, dis_gender_list, dis_race_list = stats

        vaild_acc = sum(tot_correct) * 1.0 / sum(num_samples)
        vaild_auc = sum(tot_auc) * 1.0 / sum(num_samples)

        avg_eod_gender = np.mean(eod_gender_list)
        avg_spd_gender = np.mean(spd_gender_list)
        avg_aod_gender = np.mean(aod_gender_list)
        avg_dp_dis_gender = np.mean(dp_dis_gender_list)  #
        avg_dis_gender = np.mean(dis_gender_list)

        avg_eod_race = np.mean(eod_race_list)
        avg_spd_race = np.mean(spd_race_list)
        avg_aod_race = np.mean(aod_race_list)
        avg_dp_dis_race = np.mean(dp_dis_race_list)  #
        avg_dis_race = np.mean(dis_race_list)  #

        if acc is None:
            self.rs_test_acc.append(vaild_acc)
        else:
            acc.append(vaild_acc)

        # 打印结果
        print(f"Averaged vaild Accuracy: {vaild_acc:.4f}")
        print(f"Averaged vaild AUC: {vaild_auc:.4f}")
        print(f"Averaged Gender Equal Opportunity Difference (EOD): {avg_eod_gender:.4f}")
        print(f"Averaged Gender Statistical Parity Difference (SPD): {avg_spd_gender:.4f}")
        print(f"Averaged Gender Average Odds Difference (AOD): {avg_aod_gender:.4f}")
        print(f"Averaged Gender Demographic Parity Disparity (DP-Dis): {avg_dp_dis_gender:.4f}")
        print(f"Averaged Gender Discrepancy (DIS): {avg_dis_gender:.4f}")
        print(f"Averaged Race Equal Opportunity Difference (EOD): {avg_eod_race:.4f}")
        print(f"Averaged Race Statistical Parity Difference (SPD): {avg_spd_race:.4f}")
        print(f"Averaged Race Average Odds Difference (AOD): {avg_aod_race:.4f}")
        print(f"Averaged Race Demographic Parity Disparity (DP-Dis): {avg_dp_dis_race:.4f}")
        print(f"Averaged Race Discrepancy (DIS): {avg_dis_race:.4f}")


    def print_(self, test_acc, test_auc, train_loss):
        print("Average Test Accurancy: {:.4f}".format(test_acc))
        # print("Average Test AUC: {:.4f}".format(test_auc))
        print("Average Train Loss: {:.4f}".format(train_loss))


    def print_(self, vaild_acc, vaild_auc, train_loss):
        print("Average vaild Accurancy: {:.4f}".format(vaild_acc))
        # print("Average vaild AUC: {:.4f}".format(vaild_auc))
        print("Average Train Loss: {:.4f}".format(train_loss))

    def check_done(self, acc_lss, top_cnt=None, div_value=None):
        for acc_ls in acc_lss:
            if top_cnt != None and div_value != None:
                find_top = len(acc_ls) - torch.topk(torch.tensor(acc_ls), 1).indices[0] > top_cnt
                find_div = len(acc_ls) > 1 and np.std(acc_ls[-top_cnt:]) < div_value
                if find_top and find_div:
                    pass
                else:
                    return False
            elif top_cnt != None:
                find_top = len(acc_ls) - torch.topk(torch.tensor(acc_ls), 1).indices[0] > top_cnt
                if find_top:
                    pass
                else:
                    return False
            elif div_value != None:
                find_div = len(acc_ls) > 1 and np.std(acc_ls[-top_cnt:]) < div_value
                if find_div:
                    pass
                else:
                    return False
            else:
                raise NotImplementedError
        return True

    def call_dlg(self, R):
        # items = []
        cnt = 0
        psnr_val = 0
        for cid, client_model in zip(self.uploaded_ids, self.uploaded_models):
            client_model.eval()
            origin_grad = []
            for gp, pp in zip(self.global_model.parameters(), client_model.parameters()):
                origin_grad.append(gp.data - pp.data)

            target_inputs = []
            trainloader = self.clients[cid].load_train_data()
            with torch.no_grad():
                for i, (x, y) in enumerate(trainloader):
                    if i >= self.batch_num_per_client:
                        break

                    if type(x) == type([]):
                        x[0] = x[0].to(self.device)
                    else:
                        x = x.to(self.device)
                    y = y.to(self.device)
                    output = client_model(x)
                    target_inputs.append((x, output))

            d = DLG(client_model, origin_grad, target_inputs)
            if d is not None:
                psnr_val += d
                cnt += 1

            # items.append((client_model, origin_grad, target_inputs))

        if cnt > 0:
            print('PSNR value is {:.2f} dB'.format(psnr_val / cnt))
        else:
            print('PSNR error')

        # self.save_item(items, f'DLG_{R}')

    def set_new_clients(self, clientObj):
        for i in range(self.num_clients, self.num_clients + self.num_new_clients):
            train_data = read_client_data(self.dataset, i, is_train=True)
            test_data = read_client_data(self.dataset, i, is_train=False)
            vaild_data = read_client_data(self.dataset, i, is_train=False)
            client = clientObj(self.args,
                               id=i,
                               train_samples=len(train_data),
                               test_samples=len(test_data),
                               vaild_samples=len(vaild_data),
                               train_slow=False,
                               send_slow=False)
            self.new_clients.append(client)



    # fine-tuning on new clients
    def fine_tuning_new_clients(self):
        for client in self.new_clients:
            client.set_parameters(self.global_model)
            opt = torch.optim.SGD(client.model.parameters(), lr=self.learning_rate)
            CEloss = torch.nn.CrossEntropyLoss()
            trainloader = client.load_train_data()
            client.model.train()
            for e in range(self.fine_tuning_epoch_new):
                for i, (x, y) in enumerate(trainloader):
                    if type(x) == type([]):
                        x[0] = x[0].to(client.device)
                    else:
                        x = x.to(client.device)
                    y = y.to(client.device)
                    output = client.model(x)
                    loss = CEloss(output, y)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()

    # evaluating on new clients
    def test_metrics_new_clients(self):
        num_samples = []
        tot_correct = []
        tot_auc = []
        for c in self.new_clients:
            ct, ns, auc = c.test_metrics()
            tot_correct.append(ct * 1.0)
            tot_auc.append(auc * ns)
            num_samples.append(ns)

        ids = [c.id for c in self.new_clients]

        return ids, num_samples, tot_correct, tot_auc


    # evaluating on new clients
    def vaild_metrics_new_clients(self):
        num_samples = []
        tot_correct = []
        tot_auc = []
        for c in self.new_clients:
            ct, ns, auc = c.vaild_metrics()
            tot_correct.append(ct * 1.0)
            tot_auc.append(auc * ns)
            num_samples.append(ns)

        ids = [c.id for c in self.new_clients]

        return ids, num_samples, tot_correct, tot_auc
