import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torchvision import datasets, transforms

# Define the neural network model
class NeuralNet(nn.Module):
    def __init__(self):
        super(NeuralNet, self).__init__()
        self.model = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28*28, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 10)
        )

    def forward(self, x):
        return self.model(x)

# Load the trained model
model = NeuralNet()
model.load_state_dict(torch.load("mnist_model.pth"))
model.eval()

# Load MNIST test dataset
transform = transforms.ToTensor()
test_dataset = datasets.MNIST(root='./data', train=False, transform=transform)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=1, shuffle=True)

# Select a random image from the test set
images, labels = next(iter(test_loader))
image = images[0]
true_label = labels[0].item()

# Pass the image through the model
with torch.no_grad():
    output = model(image)
    predicted = torch.argmax(output, 1).item()

# Display the image and prediction
plt.imshow(image.squeeze(), cmap='gray')
plt.title(f"True: {true_label} | Predicted: {predicted}")
plt.axis('off')
plt.savefig("prediction_result.png")
print("Image saved as prediction_result.png")