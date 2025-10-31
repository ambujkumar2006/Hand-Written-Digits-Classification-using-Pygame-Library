######################################################
####### Importing Libraries             ##############
####### Artificial Neural Network (ANN) ##############
####### Loading MNIST Dataset           ##############
####### Training the Model              ##############
####### Evaluating the Model            ##############
####### Interactive PyGame              ##############
#######  Draw Digit                     ##############
#######  Precess the Drawing            ##############
#######  Making Predictions             ##############
######################################################



import os
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import pygame
import numpy as np
import cv2

class ANN(nn.Module):
    def __init__(self):
        super(ANN, self).__init__()
        self.fc1 = nn.Linear(28*28, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, 128)
        self.fc4 = nn.Linear(128, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = x.view(-1, 28*28)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.relu(self.fc3(x))
        x = self.fc4(x)
        return x
    
# Load and preprocess the MNIST dataset
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

trainset = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform)
testset = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=transform)

trainloader = DataLoader(trainset, batch_size=64, shuffle=True)
testloader = DataLoader(testset, batch_size=64, shuffle=True)

model = ANN()
loss_fn = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Define the path for your model
MODEL_PATH = "mnist_ann.pth"

# Check if a trained model already exists
if os.path.exists(MODEL_PATH):
    # If it exists, load the saved model state
    model.load_state_dict(torch.load(MODEL_PATH))
    print(f"Loaded trained model from {MODEL_PATH}")

else:
    # If it doesn't exist, train the model
    print("No saved model found, starting training...")
    episodes = 10
    for epoch in range(episodes):
        running_loss = 0.0
        for images, labels in trainloader:
            optimizer.zero_grad()
            outputs = model(images)
            loss = loss_fn(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        print(f"Epoch: {epoch+1}, Loss: {running_loss/len(trainloader):.4f}")

    # Save the newly trained model for next time
    torch.save(model.state_dict(), MODEL_PATH)
    print(f"Model trained and saved to {MODEL_PATH}")

# --- Your original testing loop can stay the some ---
correct = 0
total = 0
model.eval() # set the model to evaluation mode

with torch.no_grad():
    for images, labels in testloader:
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    print(f"Model Accuracy: {100 * correct / total:.2f}%")

# # Train the Model
# episodes = 10

# for epoch in range(episodes):
#     loss = 0.0
#     running_loss = 0.0
#     for images, labels in trainloader:
#         optimizer.zero_grad()
#         outputs = model(images)
#         loss = loss_fn(outputs, labels)
#         loss.backward()
#         optimizer.step()
#         running_loss += loss.item()
#     print(f"epoch: {epoch+1}, Loss: {running_loss/len(trainloader):.4f}")  

# # Test the model
# correct = 0
# total = 0
# model.eval() #set the model to evaluation mode

# with torch.no_grad():
#     for images, labels in testloader:
#         outputs = model(images)
#         _, predicted = torch.max(outputs, 1) # values, indexes = torch.max(outputs, 1) 0-9
#         # outputs = torch.tensor([[2.1, 0.3, 5.6, 0.9, 3.4, 0.8, 0.5, 4.2, 1.0]]), prediction = 2
#         total += labels.size(0)
#         correct += (predicted == labels).sum().item()
#     print(f":Accuracy: {100 * correct / total:.2f}%")

## pygame

##    pygame.init()
##    window_size = 288 # 10X scale of 28*28
#     display_height = window_size + 50
#     screen = pygame.display.set_caption("draw Digit")
#     clock = pygame.time.Clock()
#     screen = pygame.display.set_caption("Draw digit")
#     clock = pygame.time.Clock()
#     screen.fill((0, 0, 0))
##    drawing = False
##     prediction = None

# def draw_digit():
#     pygame.init()
#     window_size = 288 # 10X scale of 28*28
#     display_height = window_size + 50

#     # Create the screen and set its title. That's it.
#     screen = pygame.display.set_mode((window_size, display_height))
#     pygame.display.set_caption("Draw Digit")
#     clock = pygame.time.Clock()
#     screen = pygame.display.set_caption("Draw digit")
#     clock = pygame.time.Clock()
#     screen.fill((0, 0, 0))
#     drawing = False
#     prediction = None

#     font = pygame.font.Font(None, 36)

#     while True:
#         screen.fill((0, 0, 0))
#         for event in pygame.event.get():
#             if event.type == pygame.QUIT:
#                 pygame.quit() # Properly quit pygame
#                 return
            
#             if event.type == pygame.MOUSEBUTTONDOWN:
#                 drawing = True

#             if event.type == pygame.MOUSEBUTTONUP:
#                 drawing = False

#                 # call function for prediction
#                 prediction = predict_digit(screen)

#             if event.type == pygame.KEYDOWN:
#                 if event.key == pygame.K_c:
#                     screen.fill((0, 0, 0))
#                     prediction = None

#                 if event.type == pygame.MOUSEMOTION and drawing:
#                     pygame.draw.circle(screen, (255, 255, 255), event.pos, 8)

#                     # display
#             if prediction is not None:
#                 text = font.render(f"Prediction: {prediction}", True, (0, 255, 0))
#                 screen.blit(text, (10, window_size+10))
                        
#             pygame.display.flip()
#             clock.tick(60)

def draw_digit():
    pygame.init()
    window_size = 288
    display_height = window_size + 50

    # FIX 1: Correctly initialize the screen ONE time.
    screen = pygame.display.set_mode((window_size, display_height))
    pygame.display.set_caption("Draw Digit")
    clock = pygame.time.Clock()

    drawing = False
    prediction = None
    font = pygame.font.Font(None, 36)

    while True:
        # Clear the screen at the start of every frame.
        screen.fill((0, 0, 0))

        # Handle all user input events.
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return
            
            if event.type == pygame.MOUSEBUTTONDOWN:
                drawing = True
            
            if event.type == pygame.MOUSEBUTTONUP:
                drawing = False
                prediction = predict_digit(screen)
            
            # FIX 2: MOUSEMOTION must be at this indentation level.
            if event.type == pygame.MOUSEMOTION and drawing:
                pygame.draw.circle(screen, (255, 255, 255), event.pos, 12)
            
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_c:
                    prediction = None # No need to fill screen here, the loop does it.

        # Display the prediction text (if it exists).
        if prediction is not None:
            text = font.render(f"Prediction: {prediction}", True, (0, 255, 0))
            screen.blit(text, (10, window_size + 10))
            
        # FIX 3: Update the display ONCE per frame, at the end of the while loop.
        pygame.display.flip()
        clock.tick(60)

# Process the drawing
def process_drawing(screen):
    surface = pygame.surfarray.array3d(screen)
    gray = np.dot(surface[..., :3], [0.2989, 0.587, 0.114]) # converts to grayscale
    gray = np.transpose(gray, (1, 0)) # Transpose to match MNIST orientation
    gray = cv2.resize(gray, (28, 28), interpolation=cv2.INTER_AREA)
    gray = gray.astype(np.float32) / 255.0
    gray = (gray - 0.5) / 0.5 # Normalize to [-1, 1]
    tensor = torch.tensor(gray, dtype=torch.float32).unsqueeze(0).unsqueeze(0) # [1, 1, 28, 28]
    return tensor

# predict
def predict_digit(screen):
    image = process_drawing(screen)
    if image is None:
        return None
    model.eval()
    with torch.no_grad():
        output = model(image)
        _, prediction = torch.max(output, 1)
    return prediction.item()
    
if __name__ == "__main__":
    draw_digit()
