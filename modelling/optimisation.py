import torch
from torch.optim.lr_scheduler import _LRScheduler

class TransformerLRScheduler(_LRScheduler):
    def __init__(self, optimizer, d_model, warmup_steps, last_epoch=-1, verbose=False):
        self.d_model = d_model
        self.warmup_steps = warmup_steps
        super().__init__(optimizer, last_epoch, verbose)

    def get_lr(self):
        step = max(1, self.last_epoch)
        
        # Calculate the scalar factor
        # arg1: step ^ -0.5
        arg1 = step ** -0.5
        
        # arg2: step * warmup ^ -1.5
        arg2 = step * (self.warmup_steps ** -1.5)
        
        lr = (self.d_model ** -0.5) * min(arg1, arg2)
        
        # Return a list of LRs, one for each param group in the optimizer
        return [lr for _ in self.optimizer.param_groups]
    
def configure_optimizer(model, learning_rate=0.0, weight_decay=0.1, beta1=0.9, beta2=0.98, epsilon=1e-9):
    """
    Initializes AdamW optimizer with weight decay handling.
    Note: learning_rate is set to 0.0 here because the Scheduler controls it entirely.
    """
    
    # Separate parameters into those that should and shouldn't decay
    decay_params = []
    no_decay_params = []
    no_decay_names = ["bias", "layer_norm", "norm"] 
    
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
            
        # Check if parameter name matches any no-decay string
        if any(nd in name for nd in no_decay_names):
            no_decay_params.append(param)
        else:
            decay_params.append(param)
            
    # Create parameter groups
    optim_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    
    # Initialize AdamW
    # Betas and Epsilon taken from Attention Is All You Need paper
    optimizer = torch.optim.AdamW(
        optim_groups, 
        lr=learning_rate, 
        betas=(beta1, beta2), 
        eps=epsilon
    )
    
    return optimizer