import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, MessagePassing
from torch_geometric.utils import add_self_loops, degree

# --- RATIONALE 3: Keeping our correct Laplacian Smoothing ---
class LaplacianSmoothing(MessagePassing):
    def __init__(self):
        super(LaplacianSmoothing, self).__init__(aggr='add')
        
    def forward(self, x, edge_index):
        # Add self-loops ONCE here (no other layer should add them)
        edge_index, _ = add_self_loops(edge_index, num_nodes=x.size(0))
        row, col = edge_index
        deg = degree(col, x.size(0), dtype=x.dtype)
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
        norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]
        # Propagate using the normalized adjacency
        out = self.propagate(edge_index, x=x, norm=norm)
        return out
        
    def message(self, x_j, norm):
        return norm.view(-1, 1) * x_j


class HGNN_SAIF(nn.Module):
    def __init__(self, embed_dim=80, latent_dim=20, num_nodes=5000, L=3):
        super(HGNN_SAIF, self).__init__()
        
        self.latent_dim = latent_dim
        self.num_nodes = num_nodes  # Added for node-specific parameters
        
        # Feature Encoder (FE) - MLP (Eq. 2)
        self.fe_layer1 = nn.Linear(embed_dim, 64)
        self.fe_layer2 = nn.Linear(64, 32)
        self.fe_layer3 = nn.Linear(32, latent_dim)
        
        # Graph Encoder (GE) - GCN layers with add_self_loops=False
        self.ge_layer1 = GCNConv(embed_dim, 64, add_self_loops=False)
        self.ge_layer2 = GCNConv(64, 32, add_self_loops=False)
        self.ge_layer3 = GCNConv(32, latent_dim, add_self_loops=False)
        
        # RATIONALE 2: Node-specific fusion parameters (a and b)
        # Instead of a single scalar 'alpha', the original uses per-node vectors.
        # This allows the model to dynamically weigh local vs. global features for each node.
        self.a = nn.Parameter(torch.full((num_nodes, latent_dim), 0.5), requires_grad=True)
        self.b = nn.Parameter(torch.full((num_nodes, latent_dim), 0.5), requires_grad=True)
        
        # Global fusion parameter (gamma)
        self.gamma = nn.Parameter(torch.tensor(0.7), requires_grad=True)
        
        # Weightless Laplacian smoother
        self.laplacian = LaplacianSmoothing()

    def forward(self, X_h, high_edge_index):
        """
        X_h: High-level features [Total_Nodes, embed_dim]
        high_edge_index: Adjacency list [2, num_edges] for DTI + PPI network
        """
        num_nodes = X_h.size(0)
        
        # --- PATH 1: Feature Encoder (attributes only) ---
        Z_FE = F.leaky_relu(self.fe_layer1(X_h))
        Z_FE = F.leaky_relu(self.fe_layer2(Z_FE))
        Z_FE = F.leaky_relu(self.fe_layer3(Z_FE))   # [N, latent_dim]
        
        # --- PATH 2: Graph Encoder (topology + attributes) ---
        Z_GE = torch.tanh(self.ge_layer1(X_h, high_edge_index))
        Z_GE = torch.tanh(self.ge_layer2(Z_GE, high_edge_index))
        Z_GE = torch.tanh(self.ge_layer3(Z_GE, high_edge_index))  # [N, latent_dim]
        
        # RATIONALE 2: Node-specific fusion (Equation 4 in paper)
        # Use only the first 'num_nodes' rows of a and b (slicing to match batch size)
        Z_I = (self.a[:num_nodes, :] * Z_FE) + (self.b[:num_nodes, :] * Z_GE)
        
        # --- SAIF STEP 2: Local structure enhancement (Eq. 5) ---
        Z_L = self.laplacian(Z_I, high_edge_index)
        
        # RATIONALE 1: Full Self-Correlated Global Learning (Eq. 6)
        # Calculate the full N x N correlation matrix with softmax
        S = torch.softmax(torch.mm(Z_L, Z_L.t()), dim=1)
        Z_G = torch.mm(S, Z_L)
        
        # --- SAIF STEP 4: Skip connection (Eq. 7) ---
        Z_tilde = self.gamma * Z_G + Z_L
        
        return Z_tilde

# --- Quick diagnostic test ---
if __name__ == "__main__":
    print("Testing HGNN Encoders and SAIF Module (Maximum Performance)...")
    
    num_nodes = 100
    dummy_X_h = torch.randn((num_nodes, 80))
    dummy_edge_index = torch.randint(0, num_nodes, (2, 300))
    
    hgnn = HGNN_SAIF(embed_dim=80, latent_dim=20, num_nodes=num_nodes, L=3)
    final_embeddings = hgnn(dummy_X_h, dummy_edge_index)
    
    print(f"Input shape: {dummy_X_h.shape} -> Output shape: {final_embeddings.shape}")
    print("Expected: [100, 20]")
    
    loss = final_embeddings.sum()
    loss.backward()
    print(f"Node-specific alpha grad shape: {hgnn.a.grad.shape if hgnn.a.grad is not None else 'None'}")
    print(f"Node-specific beta grad shape: {hgnn.b.grad.shape if hgnn.b.grad is not None else 'None'}")
    print(f"Gamma grad exists: {hgnn.gamma.grad is not None}")
    print("HGNN is ready for maximum performance training.")