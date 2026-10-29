import copy

import torch
import torch.nn as nn
from sklearn.metrics import precision_recall_curve, roc_auc_score

class DLModel(nn.Module):
      def __init__(self):
            super(DLModel, self).__init__()
            self.conv_kernel_size = (3, 3)
            self.pool_kernel_size = (2, 2)
            self.conv1 = nn.Conv2d(3, 32, kernel_size=self.conv_kernel_size, padding=0)
            self.bn1 = nn.BatchNorm2d(32)
            self.relu1 = nn.ReLU()
            self.pool1 = nn.MaxPool2d(kernel_size=self.pool_kernel_size, stride=2)

            self.conv2 = nn.Conv2d(32, 64, kernel_size=self.conv_kernel_size, padding=0)
            self.bn2 = nn.BatchNorm2d(64)
            self.relu2 = nn.ReLU()
            self.pool2 = nn.MaxPool2d(kernel_size=self.pool_kernel_size, stride=2)

            self.conv3 = nn.Conv2d(64, 128, kernel_size=self.conv_kernel_size, padding=0)
            self.bn3 = nn.BatchNorm2d(128)
            self.relu3 = nn.ReLU()
            self.pool3 = nn.MaxPool2d(kernel_size=self.pool_kernel_size, stride=2)

            self.conv4 = nn.Conv2d(128, 256, kernel_size=self.conv_kernel_size, padding=0)
            self.bn4 = nn.BatchNorm2d(256)
            self.relu4 = nn.ReLU()
            self.pool4 = nn.MaxPool2d(kernel_size=self.pool_kernel_size, stride=2)

            self.conv5 = nn.Conv2d(256, 512, kernel_size=self.conv_kernel_size, padding=0)
            self.bn5 = nn.BatchNorm2d(512)
            self.relu5 = nn.ReLU()
            self.pool5 = nn.MaxPool2d(kernel_size=self.pool_kernel_size, stride=2)

            self.conv6 = nn.Conv2d(512, 512, kernel_size=self.conv_kernel_size, padding=0)
            self.bn6 = nn.BatchNorm2d(512)
            self.relu6 = nn.ReLU()
            self.pool6 = nn.MaxPool2d(kernel_size=self.pool_kernel_size, stride=2)

            self.fc1 = nn.Linear(512, 512)
            self.relu7 = nn.ReLU()
            self.dropout = nn.Dropout(p=0.5)
            self.fc2 = nn.Linear(512, 1) 
            self.sigmoid = nn.Sigmoid()

      def forward(self, x):
            x = self.conv1(x)
            x = self.bn1(x)
            x = self.relu1(x)
            x = self.pool1(x)

            x = self.conv2(x)
            x = self.bn2(x)
            x = self.relu2(x)
            x = self.pool2(x)

            x = self.conv3(x)
            x = self.bn3(x)
            x = self.relu3(x)
            x = self.pool3(x)

            x = self.conv4(x)
            x = self.bn4(x)
            x = self.relu4(x)
            x = self.pool4(x)

            x = self.conv5(x)
            x = self.bn5(x)
            x = self.relu5(x)
            x = self.pool5(x)

            x = self.conv6(x)
            x = self.bn6(x)
            x = self.relu6(x)
            x = self.pool6(x)

            x = torch.flatten(x, 1) 
            x = self.fc1(x)
            x = self.relu7(x)
            x = self.dropout(x)
            x = self.fc2(x)
            x = self.sigmoid(x)

            return x

def train_model(
      model,
      train_loader,
      val_loader,
      optimizer,
      criterion=nn.BCELoss(),
      device="cuda",
      epochs=10,
      early_stopping_tolerance=5,
      best_model_path=None,
):

      all_epoch_training_loss = []
      all_epoch_val_loss = []
      best_val_loss = float("inf")
      best_model_state = None
      epochs_without_improvement = 0
      stopped_early = False

      for epoch in range(epochs):
            model.train()
            train_epoch_loss = 0
            for batch_idx, (data, target) in enumerate(train_loader):
                  data = data.to(device)
                  target = target.to(device).float().view(-1, 1)
                  optimizer.zero_grad()
                  output = model(data)
                  loss = criterion(output, target)
                  loss.backward()
                  optimizer.step()
                  train_epoch_loss += loss.item() * data.size(0)
            all_epoch_training_loss.append(
                  train_epoch_loss / len(train_loader.dataset)
            )

            model.eval()
            with torch.no_grad():
                  val_epoch_loss = 0
                  for batch_idx, (data, target) in enumerate(val_loader):
                        data = data.to(device)
                        target = target.to(device).float().view(-1, 1)
                        output = model(data)
                        val_loss = criterion(output, target)
                        val_epoch_loss += val_loss.item() * data.size(0)
            current_val_loss = val_epoch_loss / len(val_loader.dataset)
            all_epoch_val_loss.append(current_val_loss)

            if current_val_loss < best_val_loss:
                  best_val_loss = current_val_loss
                  best_model_state = copy.deepcopy(model.state_dict())
                  epochs_without_improvement = 0
                  if best_model_path is not None:
                        torch.save(best_model_state, best_model_path)
            else:
                  epochs_without_improvement += 1

            if epochs_without_improvement >= early_stopping_tolerance:
                  stopped_early = True
                  stopped_epoch = epoch + 1
                  break

      if best_model_state is not None:
            model.load_state_dict(best_model_state)

      if not stopped_early:
            stopped_epoch = len(all_epoch_training_loss)
      stop_message = f"Model stopped at epoch {stopped_epoch}"
      if stopped_early:
            stop_message += " (Early)"
      print(stop_message)
      return all_epoch_training_loss, all_epoch_val_loss

def find_best_threshold(model, val_loader, device="cuda"):
      model.eval()
      all_outputs = []
      all_targets = []
      with torch.no_grad():
            for data, target in val_loader:
                  data = data.to(device)
                  output = model(data)
                  all_outputs.append(output.cpu())
                  all_targets.append(target.view(-1, 1).cpu())

      outputs = torch.cat(all_outputs).numpy().ravel()
      targets = torch.cat(all_targets).numpy().ravel()

      precisions, recalls, thresholds = precision_recall_curve(targets, outputs)
      f1_scores = (
            2 * precisions[:-1] * recalls[:-1]
            / (precisions[:-1] + recalls[:-1] + 1e-12)
      )
      best_index = f1_scores.argmax()
      return float(thresholds[best_index])


def evaluate_model(model, test_loader, threshold=0.5, device="cuda"):
      model.eval()
      all_outputs = []
      all_targets = []
      tp = 0
      fp = 0
      tn = 0
      fn = 0
      total = 0
      with torch.no_grad():
            for data, target in test_loader:
                  data = data.to(device)
                  target = target.to(device).float().view(-1, 1)
                  output = model(data)
                  all_outputs.append(output.cpu())
                  all_targets.append(target.cpu())
                  
                  predicted = (output > threshold).float()
                  total += target.size(0)

                  tp += ((predicted == 1) & (target == 1)).sum().item()
                  fp += ((predicted == 1) & (target == 0)).sum().item()
                  tn += ((predicted == 0) & (target == 0)).sum().item()
                  fn += ((predicted == 0) & (target == 1)).sum().item()

      precision = tp / (tp + fp) if (tp + fp) > 0 else 0
      recall = tp / (tp + fn) if (tp + fn) > 0 else 0
      f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
      accuracy = (tp + tn) / total if total > 0 else 0
      outputs = torch.cat(all_outputs).numpy().ravel()
      targets = torch.cat(all_targets).numpy().ravel()
      AUC = roc_auc_score(targets, outputs) if len(set(targets)) > 1 else float("nan")

      return f1, precision, recall, accuracy, AUC
