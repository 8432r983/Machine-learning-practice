import torch
import torch.nn as nn
import torch.optim as optim

PATH = "./Pytorch_GRU/"

class GRUModel(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, num_layers=1):
        super(GRUModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        
        self.gru = nn.GRU(input_size=input_size,
                          hidden_size=hidden_size,
                          num_layers=num_layers,
                          batch_first=True)
        
        
        self.fc = nn.Linear(hidden_size, output_size)
    
    def forward(self, x):
        gru_out, h_n = self.gru(x)        
        last_output = gru_out[:, -1, :]
        output = self.fc(last_output)
        return output
    

input_size = 10
hidden_size = 20
output_size = 5

learning_rate = 1e-3

batch_size = 10
seq_length = 10

num_samples = 100
num_classes = 3

num_epochs = 100

model = GRUModel(input_size, hidden_size, output_size)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=5, factor=0.5)

X_train = torch.randn(num_samples, seq_length, input_size)
Y_train = torch.randint(0, num_classes, (num_samples,))

best_loss = float("inf")

for epoch in range(num_epochs):
    total_loss = 0
    num_batches = 0
  
    indices = torch.randperm(num_samples)
    x_train = X_train[indices]
    y_train = Y_train[indices]
    
    for i in range(0, num_samples, batch_size):
        
        batch_X = x_train[i:i+batch_size]
        batch_y = y_train[i:i+batch_size]
        
        outputs = model(batch_X)

        loss = criterion(outputs, batch_y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1
    
    epoch_loss = total_loss / num_batches
    scheduler.step(epoch_loss)
    print(f"Epoch {epoch+1}/{num_epochs}, Loss: {epoch_loss:.4f}")

    if(epoch_loss < best_loss):
        torch.save(model.state_dict(), PATH + 'gru_model.pth')
        print("model saved")