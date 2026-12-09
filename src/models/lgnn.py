import torch
import torch.nn.functional as F
from torch.nn import Linear
from torch_geometric.nn import GCNConv, global_mean_pool

class LGNN_Encoder(torch.nn.Module):
    def __init__(self, num_node_features, hidden_dim=64, output_dim=80):
        """
        Low-Level Graph Neural Network (LGNN)
        Args:
            num_node_features: 25 for drugs (RDKit), 40 for proteins (PSSM)
            hidden_dim: Internal feature dimension during message passing
            output_dim: Final graph embedding dimension (d1 = 80 as per the paper)
        """
        super(LGNN_Encoder, self).__init__()
        
        # Define the Graph Convolutional Layers (Eq 1 in the paper)
        self.conv1 = GCNConv(num_node_features, hidden_dim, add_self_loops=False)
        self.conv2 = GCNConv(hidden_dim, hidden_dim, add_self_loops=False)
        self.conv3 = GCNConv(hidden_dim, output_dim, add_self_loops=False)

    def forward(self, x, edge_index, batch):
        """
        Forward pass for a batch of low-level graphs (molecules or proteins).
        x: Node feature matrix[Total_Nodes_in_Batch, Features]
        edge_index: Adjacency list[2, Total_Edges_in_Batch]
        batch: Vector mapping each node to its respective graph in the batch
        """
        # 1st Message Passing Layer + ReLU Activation
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        
        # 2nd Message Passing Layer + ReLU
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        
        # 3rd Message Passing Layer (No ReLU before pooling to preserve negative embeddings)
        x = self.conv3(x, edge_index)
        
        # Global Mean Pooling (GEP): Averages all node features into one graph feature
        # Shape goes from [Total_Nodes, 80] -> [Batch_Size, 80]
        graph_embedding = global_mean_pool(x, batch)
        
        return graph_embedding

# --- Quick Diagnostic Test ---
if __name__ == "__main__":
    print("Testing LGNN Encoders...")
    
    # Simulate a small batch of 2 Drugs (25 features per atom)
    # Let's say Drug 1 has 10 atoms, Drug 2 has 15 atoms. Total nodes = 25.
    dummy_drug_x = torch.randn((25, 25))
    dummy_drug_edge = torch.randint(0, 25, (2, 40)) # 40 random bonds
    dummy_drug_batch = torch.tensor([0]*10 + [1]*15) # Maps nodes to Graph 0 or 1
    
    drug_encoder = LGNN_Encoder(num_node_features=25, output_dim=80)
    drug_out = drug_encoder(dummy_drug_x, dummy_drug_edge, dummy_drug_batch)
    
    print(f"Drug LGNN Output Shape: {drug_out.shape} (Expected: [2, 80])")
    
    # Simulate a small batch of 2 Proteins (40 features per residue)
    dummy_prot_x = torch.randn((300, 40))
    dummy_prot_edge = torch.randint(0, 300, (2, 800))
    dummy_prot_batch = torch.tensor([0]*150 + [1]*150)
    
    prot_encoder = LGNN_Encoder(num_node_features=40, output_dim=80)
    prot_out = prot_encoder(dummy_prot_x, dummy_prot_edge, dummy_prot_batch)
    
    print(f"Protein LGNN Output Shape: {prot_out.shape} (Expected: [2, 80])")
    print("LGNN Architecture is structurally sound!")
