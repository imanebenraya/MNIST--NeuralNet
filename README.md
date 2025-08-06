# Handwritten Digit Recognition with Neural Network (MNIST)

This project implements a simple neural network to recognize handwritten digits from the MNIST dataset using PyTorch.

## roject Structure

Neural__Network/
│
├── mnist.py # Training script
├── test_model.py # Script to evaluate the model on MNIST test dataset
├── mnist_model.pth # Trained model weights
├── predict_custom_image.py # Script to predict digits from external images
├── prediction_result_images/ # Folder containing predictions on custom images
├── data/ # Automatically created folder to store MNIST dataset
└── README.md # Project description file


## Model Architecture

The neural network consists of 3 fully connected layers:
- Input Layer: 28x28 (784) neurons
- Hidden Layer 1: 128 neurons + ReLU
- Hidden Layer 2: 64 neurons + ReLU
- Output Layer: 10 neurons (digits 0–9)

## Dependencies

- Python
- PyTorch
- torchvision
- PIL (Pillow)
- matplotlib

Install all required packages using:

```bash
pip install torch torchvision pillow matplotlib
How to Use
1. Train the model:
    python mnist.py
→ This will automatically download the MNIST dataset and save it in the data/ folder.

2. Test the model on MNIST test dataset:
    python test_model.py

3. Predict a digit from your custom image:

Place your image (my_digit.png) inside the project folder and run:
    python predict_custom_image.py

Prediction result will be saved as prediction_result.png and stored in prediction_result_images/.

Notes
The data/ folder is automatically created to store the MNIST dataset when the scripts are run for the first time.

For best results, custom images should have a white digit on a black background, similar to MNIST format. The script includes inversion logic if needed.

This model is intentionally simple — meant for learning, not for production use.

Sample Predictions
Check the prediction_result_images/ folder for example outputs.
 