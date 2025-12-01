import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

class DenseHead(nn.Module):
    def __init__(self, input_size, hidden_layers, output_size):
        super(DenseHead, self).__init__()
        
        self.fc1 = nn.Linear(input_size, hidden_layers[0])
        
        self.hidden_layers = nn.ModuleList()
        for i in range(1, len(hidden_layers)):
            self.hidden_layers.append(nn.Linear(hidden_layers[i-1], hidden_layers[i]))

        self.fc2 = nn.Linear(hidden_layers[-1], output_size)

    def forward(self, x):
        x = F.relu(self.fc1(x))

        for layer in self.hidden_layers:
            x = F.relu(layer(x))
        x = self.fc2(x)
        return x
    
class CNNBackbone(nn.Module):
    """
    Input expected shape: (batch_size, 1, H, W) or (batch_size, C, H, W)
    Output: Flattened feature vector per example.
    """
    def __init__(self, input_channels=1):
        super(CNNBackbone, self).__init__()
        
        self.conv_layers = nn.Sequential(
            nn.Conv2d(input_channels, 16, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = torch.flatten(x, start_dim=1)  # flatten all dimensions except batch
        return x