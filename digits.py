import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import pygame
import numpy as np
import cv2


class NN(nn.Module):
    def __init__(self):
        super(NN, self).__init__()

        # self.fc1 = nn.Linear(input_neurons, output_neurons)
        self.fc1 = nn.Linear(28 * 28, 256)  # fc1 is the first fully connected layer, with 784 neurons
        # and each neuron is for a single pixel, and connects to 256 neurons (bigger than before for better accuracy)

        # The second and third layer respectively
        self.fc2 = nn.Linear(256, 256)      # Bigger layers for more learning capacity
        self.fc3 = nn.Linear(256, 128) 

        # The output layer
        self.fc4 = nn.Linear(128, 10)

        # Now the ReLU function what this does is make the neural network
        # non linear so it does not collapse into a single layer by being a giant conditional, if x < 0: x = 0

        # A function is linear if f(ax + by) = af(x) + bf(y)
        # For neural networks f(x) = Wx + b
        # z1 = W1x + b1
        # z2 = W2z1 + b2 since each neuron acts on the previous layer
        # z2 = W2(W1x + b1) + b2 = (W2W1)x + W2b1 + b2
        # z2 = Wx + b so it becomes a single linear transformation which we don't want


        # Now this was because these were linear operations however with the ReLU, a non Linear operation
        # z2 = W2 * ReLU(z1) + b2, a fundamentally non linear operation, the linear chain breaks
        # and our network cannot be condensed into a single layer
        self.relu = nn.ReLU()
    
    # The forward method defines how the information flows through the neural network
    def forward(self, x):

        # Converts the 28x28 grid into a 1D vector for nn.Linear
        x = x.view(-1, 28 * 28) # -1 allows it to compute the dimensions automatically

        # Defines the network, applies the layer, and then activates it using ReLU
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.relu(self.fc3(x))
        x = self.fc4(x)
        return x  

# So the input layer represents the features of the game/program
# For the handwritten digit program, it is the pixels on the screen

# The hidden layer processes the input features using weights and biases and applies non linear transformations
# and the output layer represents the action that can be taken
# The connections have weights which can be minimized to decrease the cost function

# Now we load the MNIST database and apply the necessary transformations

transform = transforms.Compose([
    # This converts the image which has pixel values (brightness) from 0 to 255, into 0 to 1 (float)
    # and it changes the shape from (H,W,Channels) to (C,H,W) which is the standard pytorch format
    # So basically we convert our (28,28, 1) image to (1, 28, 28) tensor
    # A channel is a property, for example, 1 in this case represents brightness, For a fully colored image, we would have 3 channels, one for red, one for green one for blue, RGB
    transforms.ToTensor(),
    
    # It normalizes the pixel values from -1 to 1 and this helps gradients flow better, basically better training
    # With normalization the values go from 0 to 1 to -1 to 1 
    transforms.Normalize((0.5,), (0.5,))
    # The 0.5 centers the data but we should use the actual mean to fully normalize it, but 0.5 is just easier
])
# MNIST has 70,000 images which are presplit between train=True and train=False and we take advantage of that
# All the 60,000 images that the model will learn from 
trainset = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform)

# However these are 10,000 images that the model has never seen for testing purposes
testset = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=transform)

# These are dataloaders and the shuffle is true for better training, it gives 64 images at once but for testing we don't need the shuffle 

trainloader = DataLoader(trainset, batch_size=64, shuffle=True)
testloader = DataLoader(testset, batch_size=64, shuffle=False)

# Initializing the model
model = NN()
# This is the loss function and CrossEntropyLoss function is the standard loss function
# We are just setting up the loss function that we will be using, My books referred to it as the cost function but here they refer to it as the loss function
loss_fn = nn.CrossEntropyLoss()
# We have the optimizer with a learning rate of 0.001
# This links to the model's parameters and sets the learning rate
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Train the model
# Each epoch refers to a pass through of the training data,
# by shuffling the data in each epoch we achieve better generalization
epochs = 20  # Increased from 10 to 20 for better accuracy

# Too few epochs: Underfitting (model hasn't learned enough)
# Too many epochs: Overfitting (model memorizes training data)
for epoch in range(epochs):  # The outer loop is for each epoch, repeats the entire training process
    running_loss = 0.0  # Accumulates total loss during this epoch (will be averaged at end)
    
    # images has shape (64, 1, 28, 28) - the actual 28 x 28 pixel image
    # labels is the number, 0-9, basically what the digit actually is
    for images, labels in trainloader:  # Inner loop: iterate through all 938 batches
        
        optimizer.zero_grad()  # Clears old gradients (sets all ∂J/∂θ to zero)
        
        # FORWARD PASS - computes predictions for all 64 images
        # For each image, it does:
        # Layer 1: z⁽¹⁾ = W⁽¹⁾x + b⁽¹⁾, then a⁽¹⁾ = ReLU(z⁽¹⁾)
        # Layer 2: z⁽²⁾ = W⁽²⁾a⁽¹⁾ + b⁽²⁾, then a⁽²⁾ = ReLU(z⁽²⁾)
        # Layer 3: z⁽³⁾ = W⁽³⁾a⁽²⁾ + b⁽³⁾, then a⁽³⁾ = ReLU(z⁽³⁾)
        # Layer 4: ŷ = W⁽⁴⁾a⁽³⁾ + b⁽⁴⁾ (output logits, no ReLU)
        # Computes weighted sum, then activates with ReLU (except final layer)
        # Again activation is necessary for the neural network to learn complex patterns
        outputs = model(images)
        
        # Computes the cost function J(θ) = (1/64)Σ L(ŷ⁽ⁱ⁾, y⁽ⁱ⁾)
        # Tells us how wrong the model is (averaged over 64 images in this batch)
        loss = loss_fn(outputs, labels)
        
        # BACKPROPAGATION: computes gradients ∂J/∂θ for all parameters using chain rule
        # Calculates how each weight/bias should change to reduce loss
        loss.backward()
        
        # This of course updates the weights, uses Adam optimizer to update all parameters:
        # θ_new = θ_old - lr * (adaptive gradient based on momentum)
        optimizer.step()
        
        # Track cumulative loss for this epoch (for logging/monitoring)
        running_loss += loss.item()
    
    # Print average loss per batch for this epoch
    print(f"Epoch {epoch + 1}, Loss: {running_loss / len(trainloader):.4f}")

# Test the model

# The total number of correct predictions by the model
correct = 0
total = 0
model.eval()  # set the model to evaluation mode

with torch.no_grad():  # This disables the gradient calculation
    for images, labels in testloader:  # We get the images from the test set 
        
        # Forward pass: computes predictions through all 4 layers (weighted sums + ReLU activations)
        # Returns raw scores (logits) for each of the 10 digit classes
        outputs = model(images)

        # The _ means we ignore the values, only keep indices
        # The values are NOT probabilities, they're raw scores (logits)
        # They can be negative and don't sum to 1. We just find which has the highest score
        # Extracts the predicted class by finding the index of the maximum logit, since index is the digit from 0 - 9
        # The second argument 1 means "find max along dimension 1" (across the 10 classes)
        _, prediction = torch.max(outputs, 1)  # values, indexes = torch.max(outputs, 1)
        # Example: outputs = [[2.1, 0.3, 5.6, ...]], prediction = 2 (index of max value 5.6)

        # Counts the total number of images tested
        total += labels.size(0)

        # Counts how many predictions matched the true labels
        correct += (prediction == labels).sum().item()
        
print(f"Accuracy: {100 * correct / total:.2f}%")

# pygame
# This function creates a pygame window where you can draw a digit with your mouse
def draw_digit():
    pygame.init()
    window_size = 280  # Size of the pygame drawing window (280x280 pixels, 10X of 28x28)
    display_height = window_size + 50  # Extra 50 pixels at bottom for prediction text
    screen = pygame.display.set_mode((window_size, display_height))
    pygame.display.set_caption("Draw Digit")
    clock = pygame.time.Clock()
    screen.fill((0, 0, 0))  # Start with black background
    drawing = False  # Track whether mouse button is held down
    prediction = None  # Stores the model's prediction (0-9)

    font = pygame.font.Font(None, 36)  # Font for displaying prediction text

    # Main game loop - runs continuously until window is closed
    while True:
        # Event handling - check for user input
        for event in pygame.event.get():
            if event.type == pygame.QUIT:  # User clicked X button
                return
            if event.type == pygame.MOUSEBUTTONDOWN:  # User pressed mouse button
                drawing = True
                # Draw immediately when mouse is clicked to fix the delay issue
                pygame.draw.circle(screen, (255, 255, 255), event.pos, 8)
                
            if event.type == pygame.MOUSEBUTTONUP:  # User released mouse button
                drawing = False
                # When mouse is released, capture the drawing and predict what digit it is
                prediction = predict_digit(screen)
                
            if event.type == pygame.KEYDOWN:  # User pressed a key
                if event.key == pygame.K_c:  # Press 'C' to clear the screen
                    screen.fill((0, 0, 0))  # Clears the screen
                    prediction = None  # Reset prediction

            # While mouse button is held down and moving, draw white circles to create the digit
            if event.type == pygame.MOUSEMOTION and drawing:
                pygame.draw.circle(screen, (255, 255, 255), event.pos, 8)  # White circle with radius 8, meaning the thickness of the circle
                # Circles are continuously drawn at the current cursor position, which creates a handwritten digit effect

        # Display the prediction text at the bottom of the window if we have one
        if prediction is not None:
            text = font.render(f"Prediction: {prediction}", True, (0, 255, 0))  # Green text
            screen.blit(text, (10, window_size + 10))  # Position at bottom left (x, y)

        pygame.display.flip()  # Update the display with all the changes
        clock.tick(60)  # Run at 60 FPS


# Process the drawing and convert it to the same format as MNIST images
def process_drawing(screen):
    # Get the pixel array from the pygame screen (3D array: width x height x RGB)
    # The third parameter is the number of channels, red, blue, green in the case of RGB
    surface = pygame.surfarray.array3d(screen)
    
    # Convert RGB to grayscale using the standard luminosity method
    # These weights (0.2989, 0.587, 0.114) account for human eye sensitivity to different colors
    gray = np.dot(surface[..., :3], [0.2989, 0.587, 0.114])
    
    # Transpose to match MNIST orientation (pygame uses different coordinate system)
    gray = np.transpose(gray, (1, 0))
    
    # Find where the digit actually is by thresholding to get non-black pixels
    # This helps us crop to just the drawn digit and ignore empty space
    _, thresh = cv2.threshold(gray.astype(np.uint8), 30, 255, cv2.THRESH_BINARY)
    coords = cv2.findNonZero(thresh)
    
    if coords is not None:
        # Get bounding box around the digit (x, y coordinates and width, height)
        x, y, w, h = cv2.boundingRect(coords)
        
        # Add padding around the digit so it's not right at the edge
        # This makes it look more like MNIST digits which have some border space
        padding = 20
        x = max(0, x - padding)
        y = max(0, y - padding)
        w = min(gray.shape[1] - x, w + 2*padding)
        h = min(gray.shape[0] - y, h + 2*padding)
        
        # Crop to just the digit with padding
        cropped = gray[y:y+h, x:x+w]
        
        # Make it square by padding the shorter dimension
        # MNIST digits are square so we need to match that, otherwise the digit gets stretched
        size = max(w, h)
        square = np.zeros((size, size), dtype=np.uint8)
        
        # Center the digit in the square canvas
        x_offset = (size - w) // 2
        y_offset = (size - h) // 2
        square[y_offset:y_offset+h, x_offset:x_offset+w] = cropped
        
        # Apply Gaussian blur before resizing to reduce pixelation
        # This smooths out the image and makes it look less blocky after downsizing
        square = cv2.GaussianBlur(square, (3, 3), 0)
        
        # Now resize to 28x28 to match MNIST image size
        # INTER_AREA interpolation is best for downscaling
        gray = cv2.resize(square, (28, 28), interpolation=cv2.INTER_AREA)
    else:
        # If nothing drawn, just resize the whole screen
        gray = cv2.resize(gray, (28, 28), interpolation=cv2.INTER_AREA)
    
    # Convert pixel values from 0-255 to 0.0-1.0 (float32)
    gray = gray.astype(np.float32) / 255.0
    
    # Normalize to [-1, 1] using same normalization as training data
    # This matches the transforms.Normalize((0.5,), (0.5,)) from earlier
    gray = (gray - 0.5) / 0.5
    
    # Convert numpy array to PyTorch tensor and add batch and channel dimensions
    # unsqueeze(0) adds batch dimension, unsqueeze(0) again adds channel dimension
    # Final shape: [1, 1, 28, 28] which matches what the model expects
    tensor = torch.tensor(gray, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    return tensor


# Predict what digit was drawn using the trained model
def predict_digit(screen):
    # Process the drawing into the correct format for the model
    image = process_drawing(screen)
    if image is None:
        return None

    # Set model to evaluation mode (disables dropout, etc.)
    model.eval()
    
    # Disable gradient calculation since we're only doing inference, not training
    with torch.no_grad():
        # Forward pass: get the model's output (logits for each digit 0-9)
        output = model(image)
        
        # Find the index with the highest score - that's the predicted digit
        # The index directly corresponds to the digit (0-9)
        _, prediction = torch.max(output, 1)
    
    # Convert from tensor to Python integer and return
    return prediction.item()


# Start the drawing application
draw_digit()