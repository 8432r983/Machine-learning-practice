import torch
import torchvision
import torchvision.transforms as transforms

import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

import matplotlib.pyplot as plt
import numpy as np

batch_size = 4
learning_rate = 1e-3
epochs = 3

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

PATH = "./Pytorch_MNIST_CNN_Cuda_practice"

transform = transforms.Compose(
    [transforms.Resize((28,28)),
     transforms.ToTensor(),
     transforms.Normalize((0.5,), (0.5,))
])

trainset = torchvision.datasets.MNIST(root=PATH + '/data', train=True,download=True, transform=transform)
trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size,shuffle=True, num_workers=2, pin_memory=True)

testset = torchvision.datasets.MNIST(root=PATH + '/data', train=False,download=True, transform=transform)
testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size,shuffle=False, num_workers=2, pin_memory=True)

def imshow(img):
    img = img / 2 + 0.5     
    npimg = img.numpy()
    plt.imshow(np.transpose(npimg, (1, 2, 0)), cmap = 'gray')
    plt.show()


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, 4)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 8, 5)
        self.fc1 = nn.Linear(8 * 4 * 4, 100)
        self.fc2 = nn.Linear(100, 80)
        self.fc3 = nn.Linear(80, 10)
        #self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        # x = F.relu(self.dropout(self.fc1(x)))
        # x = F.relu(self.dropout(self.fc2(x)))
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x
    
net = Net()

criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(net.parameters(), lr=learning_rate, momentum=0.9)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=3)

net.to(device)

if __name__ == '__main__':

    # best_loss = 0.0

    # net.load_state_dict(torch.load(PATH + '/mnist_cnn_net.pth', weights_only=True))
    # with torch.no_grad():
    #     for i, data in enumerate(testloader, 0):
    #         images, labels = data
    #         images = images.to(device)
    #         labels = labels.to(device)
            
    #         outputs = net(images)
            
    #         loss = criterion(outputs, labels)
    #         best_loss += loss.item()

    # print("Saved model loss:", best_loss / len(testloader))
    # best_loss /= len(testloader)
    # best_loss *= 2000.0

    # for epoch in range(epochs): 
    #     train_loss = 0.0
    #     for i, data in enumerate(trainloader, 0):
    #         inputs, labels = data[0].to(device), data[1].to(device)

    #         optimizer.zero_grad()

    #         outputs = net(inputs)
    #         loss = criterion(outputs, labels)
    #         loss.backward()
    #         optimizer.step()

    #         train_loss += loss.item()
    #         if i % 2000 == 1999:    # print every 2000 mini-batches
    #             print(f'[{epoch + 1}, {i + 1:5d}] loss: {train_loss / 2000}')
    #             train_loss = 0.0

    #     scheduler.step(train_loss)
    #     if(train_loss < best_loss):
    #         best_loss = train_loss
    #         torch.save(net.state_dict(), PATH + '/mnist_cnn_net.pth')
    #         print("model saved")

    # print('Finished Training')

    # ---------------------------------------------------------------------------------

    net.load_state_dict(torch.load(PATH + '/mnist_cnn_net.pth', weights_only=True))

    correct = 0
    total = 0
    
    with torch.no_grad():
        for i, data in enumerate(testloader, 0):
            images, labels = data
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = net(images)
            
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            if(i % 100 == 0):
                print(f'Current accuracy of the network on the 100 test images: {100 * correct / total} %')
    print(f'Final accuracy of the network on the 10000 test images: {100 * correct / total} %')