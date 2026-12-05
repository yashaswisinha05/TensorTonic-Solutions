import torch
import torch.nn as nn

def manual_train_step(model: nn.Module, X: torch.Tensor, y: torch.Tensor, criterion: nn.Module, lr: float) -> float:
    """
    Returns the pre-update batch loss as a Python float.
    """
    
    output=model(X)
    loss=criterion(y,output)
    loss.backward()
    with torch.no_grad():
        for p in model.parameters():
            if p.grad is not None:        # skip frozen params
                p -= lr * p.grad
    model.zero_grad()
    return float(loss)
    
    pass
