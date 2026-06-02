import torch
import torch.nn as nn
import torchvision.models as models
import numpy as np
import cv2
from utils.transforms import transform

CLASSES = [
    "Intraparenchymal Hemorrhage",
    "Subdural Hemorrhage",
    "Epidural Hemorrhage",
    "Subarachnoid Hemorrhage",
    "Intraventricular Hemorrhage",
    "No Hemorrhage (Normal)"
]

def load_model():
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, len(CLASSES))
    model.eval()
    return model

model = load_model()
target_layer = model.layer4[-1]

def predict_and_gradcam(image):
    img_tensor = transform(image).unsqueeze(0)

    activations, gradients = [], []

    def forward_hook(module, input, output):
        activations.append(output)

    def backward_hook(module, grad_input, grad_output):
        gradients.append(grad_output[0])

    target_layer.register_forward_hook(forward_hook)
    target_layer.register_backward_hook(backward_hook)

    output = model(img_tensor)
    pred = torch.argmax(output).item()

    model.zero_grad()
    output[0, pred].backward()

    grad = gradients[0].mean(dim=[2, 3], keepdim=True)
    cam = (activations[0] * grad).sum(dim=1).squeeze()
    cam = np.maximum(cam.detach().numpy(), 0)
    cam /= cam.max()

    cam = cv2.resize(cam, (image.width, image.height))
    cam = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)

    combined = cv2.addWeighted(np.array(image), 0.6, cam, 0.4, 0)
    confidence = torch.softmax(output, dim=1)[0][pred].item()

    return combined, CLASSES[pred], confidence
