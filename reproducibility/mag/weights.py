"""Store CPU arrays only, without depending on a PyTorch pickle format."""
import numpy as np
import torch

def save_weights(path,model,beta=None):
    arrays={k:t.detach().cpu().numpy() for k,t in model.state_dict().items()}
    if beta is not None:
        arrays['__beta__']=beta.detach().cpu().numpy()
    np.savez(path,**arrays)

def load_weights(path,model):
    with np.load(path,allow_pickle=False) as data:
        state={k:torch.from_numpy(data[k]) for k in data.files if k!='__beta__'}
        model.load_state_dict(state,strict=True)
        return torch.from_numpy(data['__beta__']) if '__beta__' in data.files else None
