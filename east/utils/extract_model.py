import torch
from east.models import EAST

ckpt_path = "./weights/model.ckpt"  
pt_path = "./weights/model.pt"      

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ckpt = torch.load(ckpt_path, map_location=device)

model = ckpt["model"]  
if hasattr(model, "state_dict"):  
    state_dict = model.state_dict()
else:
    state_dict = model

torch.save(state_dict, pt_path)
print(f"Converted {ckpt_path} -> {pt_path}")
