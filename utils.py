import numpy as np
import torch

def policy(model, state, epsilon, device):
    if np.random.rand() <= epsilon:
        return np.random.randint(3)  # 0: hold, 1: buy, 2: sell

    state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
    with torch.no_grad():
        q_values = model(state_tensor)
    return int(q_values.argmax().item())

def shuffle_tensor(size, device):
    return torch.randperm(size, device=device)

def resume(model, cuda, resume_checkpoint):
    print(f'=> loading checkpoint: "{resume_checkpoint}"')
    checkpoint = torch.load(resume_checkpoint, map_location='cpu')
    state_dict = checkpoint.get('state_dict', checkpoint)
    model.load_state_dict(state_dict, strict=False)
    print("Checkpoint loaded successfully!")