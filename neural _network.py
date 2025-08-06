import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets , transforms
from torch.utils.data import DataLoader

transform = transforms.ToTensor()
train_dataset =datasets.MNIST(root='./data',train = True, download = True , transform =transform)
test_dataset = datasets.MNIST(root='./data', train= False, download = True, transform =transform)
train_loader = DataLoader(train_dataset, batch_size=64, shuffle = True)
test_loader =  DataLoader(test_dataset, batch_size=64,shuffle= False)

class NeuralNet(nn.Module):

    def __init__(self):

        super(NeuralNet, self).__init__()                                                        

        self.model = nn.Sequential(                              

            nn.Flatten(),
            nn.Linear(28*28,128),
            nn.ReLU(),
            nn.Linear(128,64),
            nn.ReLU(),
            nn.Linear(64,10)

        )

    def forward(self,x):

        return self.model(x)
    
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
 

model = NeuralNet().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr =0.001)

for epoch in range(5):
    
    model.train()
    running_loss = 0.0
    for images, labels in train_loader:
        images, labels = images.to(device),labels.to(device)
        optimizer.zero_grad()
        outputs =model(images)
        loss = criterion(outputs,labels)
        loss.backward()
        optimizer.step()
        running_loss +=loss.item()

    print(f"epoch {epoch+1}, loss: {running_loss/len(train_loader):.4f}")

    model.eval()
correct = 0
total = 0

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

accuracy = correct / total
print(f"Test Accuracy: {accuracy * 100:.2f}%")

torch.save(model.state_dict(), "mnist_model.pth")
print(" Model saved successfully")

              