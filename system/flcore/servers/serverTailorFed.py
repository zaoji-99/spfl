
import time
from TailorFed.system.flcore.clients.clientTailorFed import clientTailorFed
from TailorFed.system.flcore.servers.serverbase import Server
from threading import Thread
import copy
import re
import numpy as np


class TailorFed(Server):
    def __init__(self, args, times):
        super().__init__(args, times)

        # select slow clients
        self.set_slow_clients()
        self.set_clients(clientTailorFed)

        print(f"\nJoin ratio / total clients: {self.join_ratio} / {self.num_clients}")
        print("Finished creating server and clients.")

        # self.load_model()
        self.Budget = []



        self.low_clients = []
        self.medium_clients = []
        self.high_clients = []


    def train(self):
        a=0
        for i in range(self.global_rounds+1):
            # print(i)
            a = i
            s_t = time.time()
            self.selected_clients = self.select_clients()
            self.send_models()

            if i%self.eval_gap == 0:
                print(f"\n-------------Round number: {i}-------------")
                print("\nEvaluate global model")
                self.evaluate()
                self.evaluate2()

            minority_info_list = []
            client_sensitive_counts = []


            for client in self.selected_clients:
                if hasattr(client, 'id'):
                    print(f"Training on client ID: {client.id}")
                else:
                    print(f"Training on client (no ID provided)")
                output_message = client.train(a)
                match = re.search(r'Number of minority samples: (\d+\.\d+|\d+)', output_message)
                if match:
                    minority_sample_count = int(float(match.group(1)))
                    minority_info_list.append(minority_sample_count)
                    client_sensitive_counts.append(minority_sample_count)
                else:
                    print(f"Error: Unable to extract minority_sample_count for {output_message}")
                    continue
            self.receive_models()
            special_epochs = set(range(1, 100))
            if a in special_epochs:
                # self.aggregate_parameters()
                self.aggregate_parameters1(client_sensitive_counts)
            else:
                self.aggregate_parameters()
            self.Budget.append(time.time() - s_t)
            print('-' * 25, 'time cost', '-' * 25, self.Budget[-1])

            if self.auto_break and self.check_done(acc_lss=[self.rs_test_acc], top_cnt=self.top_cnt):
                break

            if self.auto_break and self.check_done(acc_lss=[self.rs_vaild_acc], top_cnt=self.top_cnt):
                break
            self.Budget.append(time.time() - s_t)
            print('-'*25, 'time cost', '-'*25, self.Budget[-1])

            if self.auto_break and self.check_done(acc_lss=[self.rs_test_acc], top_cnt=self.top_cnt):
                break
            if self.auto_break and self.check_done(acc_lss=[self.rs_vaild_acc], top_cnt=self.top_cnt):
                break

        print("\nBest accuracy.")
        print(max(self.rs_test_acc))
        print(max(self.rs_vaild_acc))
        print("\nAverage time cost per round.")
        print(sum(self.Budget[1:])/len(self.Budget[1:]))

        self.save_results()
        self.save_global_model()

        if self.num_new_clients > 0:
            self.eval_new_clients = True
            self.set_new_clients(clientTailorFed)
            print(f"\n-------------Fine tuning round-------------")
            print("\nEvaluate new clients")
            self.evaluate()
            self.evaluate2()


    def send_models(self):
        assert (len(self.clients) > 0)

        for client in self.clients:
            client.local_initialization(self.global_model)
