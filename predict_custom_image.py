import torch
import torch.nn as nn
from PIL import Image, ImageOps
import matplotlib.pyplot as plt
import torchvision.transforms as transforms

# Define the neural network model (same as the one used during training)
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

# Load the image and convert to grayscale
img = Image.open("my_digit.png").convert('L')

# Invert colors: black ↔ white (MNIST digits are white on black background)
img = ImageOps.invert(img)

# Resize the image to 28x28 pixels
img = img.resize((28, 28))

# Apply the same normalization used in MNIST preprocessing
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

img_tensor = transform(img).unsqueeze(0)  # Add batch dimension

# Make prediction
with torch.no_grad():
    output = model(img_tensor)
    predicted = torch.argmax(output, 1).item()

# Display the result
plt.imshow(img_tensor.squeeze(), cmap='gray')
plt.title(f"Predicted: {predicted}")
plt.axis('off')
plt.savefig("prediction_result.png")