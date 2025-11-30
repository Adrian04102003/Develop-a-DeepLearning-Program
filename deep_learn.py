import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import os

# --- 1. Define the CNN Model (Adapted for 32x32x3 input) ---
class SimpleCNN(nn.Module):
    """
    A basic Convolutional Neural Network (CNN) designed for 32x32 color images (like CIFAR-10).
    """
    def __init__(self, num_classes=10):
        super(SimpleCNN, self).__init__()
        # 3 input channels (RGB), 16 output features
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        # 16 input features, 32 output features
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1)
        # 32 features * 8 * 8 spatial dimensions (since 32x32 -> 16x16 -> 8x8)
        self.fc1 = nn.Linear(32 * 8 * 8, num_classes) 

    def forward(self, x):
        # 
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        # Flatten the feature map for the fully connected layer
        x = x.view(-1, 32 * 8 * 8)
        x = self.fc1(x)
        return x

# --- 2. Training and Evaluation Functions (Unchanged) ---
def train(model, device, train_loader, optimizer, criterion):
    model.train()
    total_loss = 0
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)

        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    avg_loss = total_loss / len(train_loader)
    print(f'Average Training Loss: {avg_loss:.4f}')

def test(model, device, test_loader, criterion):
    model.eval()
    test_loss = 0
    correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += criterion(output, target).item()  # Sum up batch loss
            pred = output.argmax(dim=1, keepdim=True)  # Get the index of the max log-probability
            correct += pred.eq(target.view_as(pred)).sum().item()

    # The original division by len(test_loader.dataset) for average loss is standard PyTorch practice
    test_loss /= len(test_loader.dataset)

    print(f'\nTest set: Average loss: {test_loss:.4f}, Accuracy: {correct}/{len(test_loader.dataset)} ({100. * correct / len(test_loader.dataset):.0f}%)\n')

# --- 3. Main Execution Block (Adapted for CIFAR-10 Data) ---
def main():
    # Hyperparameters
    EPOCHS = 3
    BATCH_SIZE = 64
    LEARNING_RATE = 0.001
    
    # Device setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Data transformation: Updated normalization for CIFAR-10 (3 color channels)
    CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
    CIFAR_STD = (0.2023, 0.1994, 0.2010)
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD)
    ])

    # Download and load the CIFAR-10 dataset
    data_dir = './cifar_data'
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)
        
    train_dataset = datasets.CIFAR10(data_dir, train=True, download=True, transform=transform)
    test_dataset = datasets.CIFAR10(data_dir, train=False, download=True, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=1000, shuffle=False)

    # Model, Loss, and Optimizer initialization (CIFAR-10 has 10 classes)
    model = SimpleCNN(num_classes=10).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print("--- Starting Training ---")
    for epoch in range(1, EPOCHS + 1):
        print(f"Epoch {epoch}/{EPOCHS}")
        train(model, device, train_loader, optimizer, criterion)
        test(model, device, test_loader, criterion)
    
    print("--- Training Complete ---")

if __name__ == '__main__':
    main()