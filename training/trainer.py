import torch
import torch.nn.functional as F
import torch.optim as optim
import time

class GCNTrainer:
    def __init__(self, model, lr=0.01, weight_decay=5e-4):
        self.model = model
        self.optimizer = optim.Adam(model.parameters(), 
                                    lr=lr, weight_decay=weight_decay)

    def train_epoch(self, epoch, features, adj, labels, idx_train, idx_val):
        t = time.time()
        self.model.train()
        self.optimizer.zero_grad()
        
        output = self.model(features, adj)
        loss_train = F.nll_loss(output[idx_train], labels[idx_train])
        acc_train = self.accuracy(output[idx_train], labels[idx_train])
        
        loss_train.backward()
        self.optimizer.step()

        # Validation
        self.model.eval()
        output = self.model(features, adj)
        loss_val = F.nll_loss(output[idx_val], labels[idx_val])
        acc_val = self.accuracy(output[idx_val], labels[idx_val])

        print(f'Epoch: {epoch+1:04d}',
              f'loss_train: {loss_train.item():.4f}',
              f'acc_train: {acc_train:.4f}',
              f'loss_val: {loss_val.item():.4f}',
              f'acc_val: {acc_val:.4f}',
              f'time: {time.time() - t:.4f}s')
        
        return loss_val.item()

    @staticmethod
    def accuracy(output, labels):
        preds = output.max(1)[1].type_as(labels)
        correct = preds.eq(labels).double()
        correct = correct.sum()
        return correct / len(labels)

    @torch.no_grad()
    def test(self, features, adj, labels, idx_test):
        self.model.eval()
        output = self.model(features, adj)
        loss_test = F.nll_loss(output[idx_test], labels[idx_test])
        acc_test = self.accuracy(output[idx_test], labels[idx_test])
        print(f"Test set results:",
              f"loss= {loss_test.item():.4f}",
              f"accuracy= {acc_test:.4f}")
        return acc_test
