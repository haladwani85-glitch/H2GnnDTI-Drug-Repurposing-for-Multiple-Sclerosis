import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv

# Import our custom modules
from models.lgnn import LGNN_Encoder
from models.hgnn import HGNN_SAIF

class H2GnnDTI_Model(nn.Module):
    def __init__(self, drug_features=25, prot_features=40, d1=80, d2=20, num_drugs=2187, num_prots=5909):
        super(H2GnnDTI_Model, self).__init__()
        
        self.num_drugs = num_drugs
        self.num_prots = num_prots
        
        # 1. Micro-Level Encoders
        self.drug_encoder = LGNN_Encoder(num_node_features=drug_features, output_dim=d1)
        self.prot_encoder = LGNN_Encoder(num_node_features=prot_features, output_dim=d1)
        
        # 2. Macro-Level Fusion (Pass the total number of nodes for node-specific parameters)
        total_high_level_nodes = num_drugs + num_prots
        self.hgnn = HGNN_SAIF(embed_dim=d1, latent_dim=d2, num_nodes=total_high_level_nodes, L=3)
        
        # 3. Symmetric Graph Decoder (Eq. 8)
        self.decoder_gcn = GCNConv(d2, d2)
        
    def forward(self, drug_data, prot_batches, high_edge_index, query_edges):
        """
        drug_data: Batched PyG Data object containing all drugs
        prot_batches: LIST of Batched PyG Data objects containing chunks of proteins
        """
        # --- PHASE 1: MICRO-LEVEL (LGNN) ---
        Z_drugs = self.drug_encoder(drug_data.x, drug_data.edge_index, drug_data.batch)
        
        # Process proteins in memory-efficient chunks
        Z_prots_list =[]
        for p_batch in prot_batches:
            z = self.prot_encoder(p_batch.x, p_batch.edge_index, p_batch.batch)
            Z_prots_list.append(z.to(Z_drugs.device)) # Send to GPU 0 immediately to free GPU 1
            
        # Stitch them back together perfectly
        Z_prots = torch.cat(Z_prots_list, dim=0)
        
        # Concatenate Drugs and Proteins
        X_h = torch.cat([Z_drugs, Z_prots], dim=0) 
        
        # --- PHASE 2: MACRO-LEVEL (HGNN & SAIF) ---
        Z_tilde = self.hgnn(X_h, high_edge_index) 
        
        # --- PHASE 3: DECODER ---
        Z_decoded = torch.tanh(self.decoder_gcn(Z_tilde, high_edge_index))
        
        drug_indices = query_edges[0, :]
        target_indices = query_edges[1, :]
        
        drug_embeds = Z_decoded[drug_indices]
        target_embeds = Z_decoded[target_indices]
        
        logits = (drug_embeds * target_embeds).sum(dim=1)
        # We return raw logits to ensure numerical stability during AMP training
        return logits

# --- Quick Diagnostic Test ---
if __name__ == "__main__":
    from torch_geometric.data import Data, Batch
    import random
    
    print("Testing Master H2GnnDTI Model...")
    
    num_drugs = 5
    num_prots = 10
    total_nodes = num_drugs + num_prots
    
    # Simulate Drug Batch (e.g. 5 drugs, ~15 atoms each)
    d_x = torch.randn((75, 25))
    d_edge = torch.randint(0, 75, (2, 100))
    d_batch = torch.tensor([i // 15 for i in range(75)])
    drug_batch_obj = Batch(x=d_x, edge_index=d_edge, batch=d_batch)
    
    # Simulate Protein Batch (e.g. 10 proteins, ~100 residues each)
    p_x = torch.randn((1000, 40))
    p_edge = torch.randint(0, 1000, (2, 2000))
    p_batch = torch.tensor([i // 100 for i in range(1000)])
    prot_batch_obj = Batch(x=p_x, edge_index=p_edge, batch=p_batch)
    
    # Simulate High-Level Graph (e.g. 50 known DTI/PPI edges)
    high_level_edges = torch.randint(0, total_nodes, (2, 50))
    
    # Simulate Query (Predicting 8 specific Drug-Target pairs)
    # Row 0: Drug Indices (0 to 4)
    # Row 1: Target Indices (5 to 14)
    query_edges = torch.tensor([[0, 1, 2, 3, 4, 0, 1, 2],[5, 6, 7, 8, 9, 10, 11, 12]
    ])
    
    # Initialize Master Model
    model = H2GnnDTI_Model(num_drugs=num_drugs)
    
    # End-to-End Forward Pass!
    predictions = model(drug_batch_obj, prot_batch_obj, high_level_edges, query_edges)
    
    print(f"Number of Query Edges: {query_edges.shape[1]}")
    print(f"Output Predictions Shape: {predictions.shape} (Expected: [8])")
    print(f"Sample Probabilities: {predictions[:3].detach().numpy()}")
    print("\nMASTER END-TO-END MODEL SUCCESSFULLY BUILT!")
