import torch

def gradient_accumulation(w_init: torch.Tensor, micro_batches: list, lr: float, accum_steps: int) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Returns (final_weights, last_mean_gradient) as float32 tensors.
    """
    w = w_init.clone().to(torch.float32)
    n = len(micro_batches)
    if n == 0 or accum_steps <= 0:
        raise ValueError("need at least one micro-batch and accum_steps > 0")

    last_mean_grad = torch.zeros_like(w)

    for start in range(0, n, accum_steps):
        group = micro_batches[start : start + accum_steps]
        k = len(group)
        grad_sum = torch.zeros_like(w)

        for x_raw, y_raw in group:
            x = torch.as_tensor(x_raw, dtype=torch.float32)   # shape (2,)
            y = torch.as_tensor(y_raw, dtype=torch.float32)   # scalar
            pred = (w * x).sum()                              # w · x  (scalar)
            grad_sum += 2.0 * (pred - y) * x                  # dL/dw

        last_mean_grad = grad_sum / k
        w = w - lr * last_mean_grad

    return w, last_mean_grad
    pass
