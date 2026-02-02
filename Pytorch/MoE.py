import torch 
import torch.nn as nn
import torch.nn.functional as F


class Expert(nn.Module):
    """
    Expert is one FFN block inside an LLM

    In a standart Transformer : Attention -> FFN(Dense, always excuted)
    In an MoE Transformer     : Attention -> ONE of MANY FFNs (sparsely excuted)

    This class represents One such FFN  
    """
    
    def __init__(self, input_dim, output_dim):
        super().__init__()

        # In LLMs, this is typically:
        # Linear -> Activation -> Linear
        # Here we simplify it to one Linear + ReLU
        self.fc = nn.Linear(input_dim, output_dim) # nn.Linear => y = xW^T + b

    def forward(self, x):
        # Token feedforwart computation
        return F.relu(self.fc(x))
    

class MoELayer(nn.Module):
    """
    Moe Layer replaces the FFN layer in a Transformer block.
    
    Standard LLM : x -> FFN(x)
    MoE LLM      : x -> Gate(x) -> select experts -> weighted sum of FFNs
    """
    def __init__(self, input_dim, output_dim, num_experts=4, k=2):
        super().__init()
        self.num_experts = num_experts # Num of FFN blocks (experts)
        self.k = k # top-k experts
        self.experts = nn.ModuleList([Expert(input_dim, output_dim) for _ in range(num_experts)])
        self.gate = nn.Linear(input_dim, num_experts) # how to excute FFN

    def forward(self, x):
        gate_scores = self.gate(x) # Determine what FFN should selected?
        topk_scores, topk_indices = torch.topk(gate_scores, self.k, dim=1) # Top-k gating
        topk_probs = F.softmax(topk_scores, dim=1)

        out = 0
        for i in range(self.k):
            idx = topk_indices[:, i] # Each token, excute other FFN
            
            # Main of MoE concepts
            expert_out = torch.stack([self.experts[j](x[b].unsqueeze(0))
                for b, j in enumerate(idx)])
            
            # Return every FFNs output 
            # shuffle % of gate
            # to One hidden state 
            out += expert_out.squeeze(1) * topk_probs[:, i].unsqueeze(1)
            
        return out