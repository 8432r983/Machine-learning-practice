import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import matplotlib.pyplot as plt

batch_size = 256
learning_rate = 1e-3
num_epochs = 100
latent_dim = 30

PATH = "Pytorch_VAE_MNIST/"

transform = transforms.Compose([transforms.ToTensor()])
train_dataset = datasets.MNIST(root=PATH + "mnist", train=True, transform=transform, download=True)
train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=False)

class VAE(nn.Module):
    def __init__(self):
        super(VAE, self).__init__()
        self.fc1 = nn.Linear(28*28, 400)
        self.fc2_mean = nn.Linear(400, latent_dim)
        self.fc2_logvar = nn.Linear(400, latent_dim)
        self.fc3 = nn.Linear(latent_dim, 400)
        self.fc4 = nn.Linear(400, 28*28)
    
    def encode(self, x):
        h1 = torch.relu(self.fc1(x))
        return self.fc2_mean(h1), self.fc2_logvar(h1)
    
    def reparameterize(self, mean, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mean + eps * std
    
    def decode(self, z):
        h3 = torch.relu(self.fc3(z))
        return torch.sigmoid(self.fc4(h3))
    
    def forward(self, x):
        mean, logvar = self.encode(x.view(-1, 28*28))
        z = self.reparameterize(mean, logvar)
        return self.decode(z), mean, logvar
    

def loss_function(recon_x, x, mean, logvar):
    BCE = nn.functional.binary_cross_entropy(recon_x, x.view(-1, 28*28), reduction='sum')
    KLD = -0.5 * torch.sum(1 + logvar - mean.pow(2) - logvar.exp())
    return BCE + KLD
    

def generate_images(model, num_images=30):
    model.eval()
    with torch.no_grad():
        # z = torch.randn(num_images, model.fc2_mean.in_features)
        z = torch.randn(model.fc2_mean.in_features, num_images)
        generated = model.decode(z).view(-1, 1, 28, 28).cpu().numpy()
        fig, axes = plt.subplots(2, 10, figsize=(10, 2))
        for i, ax in enumerate(axes.flat):
            ax.imshow(generated[i][0], cmap='gray')
            ax.axis('off')
        plt.tight_layout()
    return plt


def evalSavedModel():
    savedModel = VAE()
    savedModel.load_state_dict(torch.load(PATH + 'vae_model.pth', weights_only=True))
    optimizer = optim.Adam(savedModel.parameters(), lr=learning_rate)

    train_loss = 0
    for data, _ in train_loader:
        data = data.view(-1, 28*28)
        optimizer.zero_grad()
        recon_batch, mean, logvar = savedModel(data)
        loss = loss_function(recon_batch, data, mean, logvar)
        loss.backward()
        train_loss += loss.item()
        optimizer.step()

    return train_loss


model = VAE()
model.load_state_dict(torch.load(PATH + 'vae_model.pth', weights_only=True))

optimizer = optim.Adam(model.parameters(), lr=learning_rate)
# #optimizer = optim.SGD(model.parameters(), lr=learning_rate)
model.train()

scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=3, factor=0.5)

# past_train_loss = 97.0#float("inf")
past_train_loss = evalSavedModel()
print("Saved model loss:", past_train_loss / len(train_loader.dataset))

for epoch in range(num_epochs):
# epoch = 0
# while True:
#   epoch += 1
    train_loss = 0
    for data, _ in train_loader:
        data = data.view(-1, 28*28)
        optimizer.zero_grad()
        recon_batch, mean, logvar = model(data)
        loss = loss_function(recon_batch, data, mean, logvar)
        loss.backward()
        train_loss += loss.item()
        optimizer.step()
    
    scheduler.step(train_loss/len(train_loader.dataset))
    #print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {train_loss/len(train_loader.dataset):.4f}')
    print(f'Epoch [{epoch}], Loss: {train_loss/len(train_loader.dataset):.4f}')
    if(train_loss < past_train_loss):
        past_train_loss = train_loss
        torch.save(model.state_dict(), PATH + 'vae_model.pth')
        print("Model Saved")

# model = VAE()
# model.load_state_dict(torch.load(PATH + 'vae_model.pth', weights_only=True))

plt = generate_images(model)
plt.show()