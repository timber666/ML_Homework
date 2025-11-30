import torch.nn as nn
import torch

# In project 5, you need to adjust the model architecture.
class MyCNN(nn.Module):
    def __init__(self):
        super(MyCNN, self).__init__()

        ################################ you need to modify the cnn model here ################################

        # after convolutoin, the feature map size = ((origin + padding*2 - kernel_size) / stride) + 1
        # input_shape=(3,224,224)
        self.cnn1 = nn.Conv2d(in_channels=3, out_channels=64, kernel_size=3, stride=1, padding=1)   # ((224+2*1-3)/1)+1=224  # output_shape=(64,224,224)
        self.relu1 = nn.ReLU()
        # add batch normalization, size must equal to the output of CNN(out_channels)
        self.bn1 = nn.BatchNorm2d(64)
        self.maxpool1 = nn.MaxPool2d(kernel_size=2, stride=2)   # output_shape=(64,112,112) # (224)/2

        self.cnn2 = nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1)   # output_shape=(128,112,112)
        self.relu2 = nn.ReLU()
        self.bn2 = nn.BatchNorm2d(64)
        self.maxpool2 = nn.MaxPool2d(kernel_size=2)    # output_shape=(64,56,56)

        self.cnn3 = nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1)   # output_shape=(64,56,56)
        self.relu3 = nn.ReLU()
        self.bn3 = nn.BatchNorm2d(64)
        self.maxpool3 = nn.MaxPool2d(kernel_size=2)    # output_shape=(64,28,28)
        
        # a new layer
        self.cnn4 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.relu4 = nn.ReLU()
        self.bn4 = nn.BatchNorm2d(128)
        self.maxpool4 = nn.MaxPool2d(kernel_size=2) 
        
        self.cnn5 = nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1)
        self.relu5 = nn.ReLU()
        self.bn5 = nn.BatchNorm2d(256)
        self.maxpool5 = nn.MaxPool2d(kernel_size=2) 

        # self.fc1 = nn.Linear(64*28*28, 512)
        # reshape the size
        self.fc1 = nn.Linear(256 * 7 * 7, 512) 
        self.relu5 = nn.ReLU()
        # add dropout
        self.dropout1 = nn.Dropout(p=0.3)
        
        self.fc2 = nn.Linear(512, 512)
        self.relu6 = nn.ReLU()
        self.dropout2 = nn.Dropout(p=0.3)
        
        self.fc3 = nn.Linear(512, 12)
        # =================================================================================================== #

    def forward(self, x):
        
        ################################ you need to modify the cnn model here ################################
        out = self.cnn1(x)
        out = self.bn1(out)
        out = self.relu1(out)
        out = self.maxpool1(out)
        
        out = self.cnn2(out)
        out = self.bn2(out)
        out = self.relu2(out)
        out = self.maxpool2(out)
        
        out = self.cnn3(out)
        out = self.bn3(out)
        out = self.relu3(out)
        out = self.maxpool3(out)

        out = self.cnn4(out)    
        out = self.bn4(out)
        out = self.relu4(out)
        out = self.maxpool4(out)
        
        out = self.cnn5(out)    
        out = self.bn5(out)
        out = self.relu5(out)
        out = self.maxpool5(out)

        out = torch.flatten(out, 1)
        out = self.fc1(out)
        out = self.relu5(out)
        out = self.dropout1(out)
        
        out = self.fc2(out)
        out = self.relu6(out)
        out = self.dropout2(out)
        
        out = self.fc3(out)
        # =================================================================================================== #

        return out