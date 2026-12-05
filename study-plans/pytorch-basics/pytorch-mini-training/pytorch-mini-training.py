import torch
import torch.nn as nn

def train_epoch(model: nn.Module, dataloader: torch.utils.data.DataLoader, criterion: nn.Module, optimizer: torch.optim.Optimizer) -> float:
    """
    Returns the mean batch loss as a Python float.
    """
    model.train()
    num_batches = 0
    total_loss = 0
    for inputs, targets in dataloader:          
        optimizer.zero_grad()
        outputs = model(inputs)                 
        loss = criterion(outputs, targets)      
        loss.backward()                         
        optimizer.step()                        # update weights

        total_loss += loss.item()               # accumulate scalar loss
        num_batches += 1

    if num_batches == 0:
        return 0.0                              # or raise, depending on preference

    return total_loss / num_batches  
