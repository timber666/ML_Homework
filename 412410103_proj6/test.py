import torch
import pandas as pd
from models.model import MyCNN
from datasets.dataloader import make_test_dataloader

import os
from tqdm import tqdm

class_names = ['Black-grass', 'Charlock', 'Cleavers', 'Common Chickweed', 'Common wheat', 'Fat Hen', 'Loose Silky-bent', 'Maize', 'Scentless Mayweed', 'Shepherds Purse', 'Small-flowered Cranesbill', 'Sugar beet']

def predict_test_data(model, test_loader):
    model.eval()
    predictions = []

    with torch.no_grad():
        for images in tqdm(test_loader, desc="Predicting"):
            images = images.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            predictions.extend([class_names[p] for p in predicted.cpu().numpy()])

    return predictions

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

base_path = os.path.dirname(os.path.abspath(__file__))
test_data_path = os.path.join(base_path, "plant-seedlings-classification", "test")
weight_path = os.path.join(base_path, "weights", "weight.pth")

# load model and use weights we saved before
model = MyCNN()
model.load_state_dict(torch.load(weight_path))
model = model.to(device)

# make dataloader for test data
test_loader = make_test_dataloader(test_data_path)

predictions = predict_test_data(model, test_loader)

dfDict = {
    'file': os.listdir(test_data_path),
    'species': predictions
}

df = pd.DataFrame(dfDict)

csv_file_path = os.path.join(base_path, "predictions.csv")
df.to_csv(csv_file_path, index=False)

print(f"Predictions saved to {csv_file_path}")

# =============================================================================
# import torch
# import pandas as pd
# import os
# from torchvision import models, transforms
# from torch.utils.data import DataLoader
# from torchvision.datasets import ImageFolder
# from tqdm import tqdm
# 
# class_names = ['Black-grass', 'Charlock', 'Cleavers', 'Common Chickweed', 
#                'Common wheat', 'Fat Hen', 'Loose Silky-bent', 'Maize', 
#                'Scentless Mayweed', 'Shepherds Purse', 'Small-flowered Cranesbill', 'Sugar beet']
# 
# device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
# 
# base_path = os.path.dirname(os.path.abspath(__file__))
# test_data_path = os.path.join(base_path, "plant-seedlings-classification", "test")
# weight_path = os.path.join(base_path, "weights", "weight.pth")
# 
# test_transform = transforms.Compose([
#     transforms.Resize((224, 224)),
#     transforms.ToTensor(),
#     transforms.Normalize(mean=[0.485, 0.456, 0.406],
#                          std=[0.229, 0.224, 0.225])
# ])
# 
# test_dataset = ImageFolder(
#     root=os.path.join(test_data_path, '..'),
#     transform=test_transform
# )
# 
# test_dataset.samples = [
#     (os.path.join(test_data_path, fname), 0) for fname in os.listdir(test_data_path)
# ]
# 
# test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
# 
# model = models.resnet18(pretrained=False)
# model.fc = torch.nn.Linear(model.fc.in_features, 12)
# model.load_state_dict(torch.load(weight_path))
# model = model.to(device)
# model.eval()
# 
# predictions = []
# with torch.no_grad():
#     for images, _ in tqdm(test_loader, desc="Predicting"):
#         images = images.to(device)
#         outputs = model(images)
#         _, predicted = torch.max(outputs, 1)
#         predictions.extend([class_names[p] for p in predicted.cpu().numpy()])
# 
# df = pd.DataFrame({
#     'file': os.listdir(test_data_path),
#     'species': predictions
# })
# 
# csv_file_path = os.path.join(base_path, "predictions.csv")
# df.to_csv(csv_file_path, index=False)
# print(f"Predictions saved to {csv_file_path}")
# =============================================================================
