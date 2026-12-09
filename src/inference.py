import os
import torch
from torch_geometric.data import Batch
import pandas as pd
import numpy as np
from tqdm import tqdm

from models.h2gnndti import H2GnnDTI_Model

# --- 1. DUAL GPU CONFIGURATION ---
num_gpus = torch.cuda.device_count()
device0 = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
device1 = torch.device('cuda:1' if num_gpus > 1 else 'cuda:0')

print(f"Initializing Inference Engine on Dual GPUs...")

data_dir = '../data' # relative to src/
processed_dir = os.path.join(data_dir, 'processed')
splits_dir = os.path.join(data_dir, 'splits')
models_dir = os.path.join(data_dir, 'models_saved')
results_dir = os.path.join(data_dir, '../results')
os.makedirs(results_dir, exist_ok=True)

# --- 2. LOAD GRAPH DATA ---
print("Loading Model Tensors...")
drug_graphs = torch.load(os.path.join(processed_dir, 'drug_graphs.pt'), weights_only=False)
prot_graphs = torch.load(os.path.join(processed_dir, 'protein_graphs.pt'), weights_only=False)

num_drugs = len(drug_graphs)
num_prots = len(prot_graphs)

drug_batch = Batch.from_data_list(drug_graphs).to(device0)
prot_batches = [Batch.from_data_list(prot_graphs[i:i+500]).to(device1) for i in range(0, num_prots, 500)]

train_pos_edges = torch.load(os.path.join(splits_dir, 'train_pos_edges.pt'), weights_only=False).to(device0)
test_pos_edges = torch.load(os.path.join(splits_dir, 'test_pos_edges.pt'), weights_only=False).to(device0)
ppi_edges = torch.load(os.path.join(splits_dir, 'ppi_edges.pt'), weights_only=False).to(device0)

# The HGNN needs the full topology
high_edge_index = torch.cat([train_pos_edges, ppi_edges], dim=1)

# Compile a set of all KNOWN interactions so we don't "rediscover" existing drugs
known_edges_cpu = torch.cat([train_pos_edges, test_pos_edges], dim=1).cpu().numpy()
known_set = set(zip(known_edges_cpu[0], known_edges_cpu[1]))

# --- 3. LOAD MAPPINGS & FILTER FOR REPURPOSING ---
print("Mapping Biological Context...")
drug_map = pd.read_csv(os.path.join(processed_dir, 'drug_mapping.csv'))
prot_map = pd.read_csv(os.path.join(processed_dir, 'protein_mapping.csv'))
ms_targets = pd.read_csv(os.path.join(data_dir, 'raw', 'ms_targets_weighted.csv'))

# Only select FDA "Approved" drugs for practical repurposing
approved_drugs = drug_map[drug_map['groups'].str.contains('approved', case=False, na=False)]
approved_drug_indices = approved_drugs['graph_index'].tolist()

# Merge protein mapping with MS Disease Scores
# The prot_map ALREADY contains 'Target Symbol' and 'Overall Association Score'
# Filter for strictly MS-related proteins (Score > 0.0)
ms_prots = prot_map[prot_map['Overall Association Score'] > 0.0].copy()
ms_prot_indices = (ms_prots['graph_index'] + num_drugs).tolist() # Shift index for global graph

# --- 4. GENERATE NOVEL QUERIES ---
print(f"Generating queries for {len(approved_drug_indices)} Approved Drugs against {len(ms_prot_indices)} MS Targets...")
novel_queries =[]

for d in approved_drug_indices:
    for p in ms_prot_indices:
        # Only predict if the interaction is currently UNKNOWN
        if (d, p) not in known_set:
            novel_queries.append([d, p])

novel_queries_tensor = torch.tensor(novel_queries, dtype=torch.long).T.to(device0)
total_queries = novel_queries_tensor.shape[1]
print(f"Total Novel Combinations to Predict: {total_queries:,}")

# --- 5. LOAD MODEL & RUN INFERENCE ---
model = H2GnnDTI_Model(drug_features=25, prot_features=40, d1=80, d2=20, num_drugs=num_drugs).to(device0)
model.prot_encoder = model.prot_encoder.to(device1)

# Load the winning weights
model.load_state_dict(torch.load(os.path.join(models_dir, 'h2gnndti_best_model.pth')))
model.eval()

print("Unleashing AI Inference Engine...")
batch_size = 50000 # Process in batches to prevent OOM during massive query sets
all_probs =[]

with torch.no_grad():
    with torch.amp.autocast('cuda'):
        for i in tqdm(range(0, total_queries, batch_size)):
            query_batch = novel_queries_tensor[:, i:i+batch_size]
            
            # Model returns raw logits
            logits = model(drug_batch, prot_batches, high_edge_index, query_batch)
            
            # Apply Sigmoid to get probability (0.0 to 1.0)
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.extend(probs)

# --- 6. COMPILE RESULTS ---
print("Compiling Thesis Deliverable...")
results_df = pd.DataFrame({
    'drug_graph_index': novel_queries_tensor[0].cpu().numpy(),
    'prot_graph_index': novel_queries_tensor[1].cpu().numpy() - num_drugs, # Shift back
    'H2GnnDTI_Probability': all_probs
})

# Merge Biological Names
results_df = results_df.merge(drug_map[['graph_index', 'drug_name', 'drugbank_id', 'smiles']], 
                              left_on='drug_graph_index', right_on='graph_index', how='left')
results_df = results_df.merge(ms_prots[['graph_index', 'Target Symbol', 'UniProt ID', 'Overall Association Score']], 
                              left_on='prot_graph_index', right_on='graph_index', how='left')

# Clean up and Sort
final_columns =['drug_name', 'drugbank_id', 'Target Symbol', 'UniProt ID', 
                 'H2GnnDTI_Probability', 'Overall Association Score', 'smiles']
results_df = results_df[final_columns]

# Sort by highest AI Probability
results_df = results_df.sort_values(by='H2GnnDTI_Probability', ascending=False).reset_index(drop=True)

# Save the Top 1000 Candidates
output_file = os.path.join(results_dir, 'top_ms_repurposing_candidates.csv')
results_df.head(1000).to_csv(output_file, index=False)

print(f"\n--- INFERENCE COMPLETE ---")
print(f"Saved Top 1,000 Multiple Sclerosis Repurposing Candidates to: {output_file}")
print("\nTop 5 AI Discoveries:")
print(results_df[['drug_name', 'Target Symbol', 'H2GnnDTI_Probability']].head(5).to_string(index=False))