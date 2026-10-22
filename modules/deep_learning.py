import torch
import torch.nn as nn
from torchmetrics.classification import BinaryAUROC

class DLModel(nn.Module):
      def __init__(self):
            super(DLModel, self).__init__()
            self.conv_kernel_size = (3, 3)
            self.pool_kernel_size = (2, 2)
            self.conv1 = nn.Conv2d(3, 32, kernel_size=self.conv_kernel_size, padding=0)
            self.relu1 = nn.ReLU()
            self.pool1 = nn.MaxPool2d(kernel_size=self.pool_kernel_size, stride=2)

            self.conv2 = nn.Conv2d(32, 64, kernel_size=self.conv_kernel_size, padding=0)
            self.relu2 = nn.ReLU()
            self.pool2 = nn.MaxPool2d(kernel_size=self.pool_kernel_size, stride=2)

            self.conv3 = nn.Conv2d(64, 128, kernel_size=self.conv_kernel_size, padding=0)
            self.relu3 = nn.ReLU()
            self.pool3 = nn.MaxPool2d(kernel_size=self.pool_kernel_size, stride=2)

            self.conv4 = nn.Conv2d(128, 256, kernel_size=self.conv_kernel_size, padding=0)
            self.relu4 = nn.ReLU()
            self.pool4 = nn.MaxPool2d(kernel_size=self.pool_kernel_size, stride=2)

            self.fc1 = nn.Linear(256 * 12 * 12, 512)
            self.relu5 = nn.ReLU()
            self.fc2 = nn.Linear(512, 1) 
            self.sigmoid = nn.Sigmoid()

      def forward(self, x):
            x = self.conv1(x)
            x = self.relu1(x)
            x = self.pool1(x)

            x = self.conv2(x)
            x = self.relu2(x)
            x = self.pool2(x)

            x = self.conv3(x)
            x = self.relu3(x)
            x = self.pool3(x)

            x = self.conv4(x)
            x = self.relu4(x)
            x = self.pool4(x)

            x = torch.flatten(x, 1) 
            x = self.fc1(x)
            x = self.relu5(x)
            x = self.fc2(x)
            x = self.sigmoid(x)

            return x

def train_model(model, train_loader, val_loader,optimizer, criterion=nn.BCELoss(), device="cuda"
                ,epochs=10):
      epoch_training_loss=[]
      epoch_val_loss=[]

      for epoch in range(epochs):
            model.train()
            epoch_loss=0
            for batch_idx, (data, target) in enumerate(train_loader):
                  data = data.to(device)
                  target = target.to(device).float().view(-1, 1)
                  optimizer.zero_grad()
                  output = model(data)
                  loss = criterion(output, target)
                  loss.backward()
                  optimizer.step()
                  epoch_loss+=loss.item()*data.size(0)
            epoch_training_loss.append(epoch_loss/len(train_loader.dataset))
            model.eval()
            with torch.no_grad():
                  epoch_loss=0      
                  for batch_idx, (data, target) in enumerate(val_loader):
                        data = data.to(device)
                        target = target.to(device).float().view(-1, 1)
                        output = model(data)
                        val_loss = criterion(output, target)
                        epoch_loss+=val_loss.item()*data.size(0)
                  epoch_val_loss.append(epoch_loss/len(val_loader.dataset))
      return epoch_training_loss, epoch_val_loss

def evaluate_model(model, test_loader, threshold =0.5, device="cuda"):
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
      auroc_evaluator = BinaryAUROC()
      AUC = auroc_evaluator(torch.cat(all_outputs), torch.cat(all_targets))

      return f1, precision, recall, accuracy, AUC
