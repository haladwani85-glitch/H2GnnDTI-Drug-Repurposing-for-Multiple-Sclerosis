import os
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

import torch
import torch.nn.functional as F
from torch_geometric.data import Batch
from sklearn.metrics import roc_auc_score, average_precision_score
import pandas as pd
import numpy as np
import random
from models.h2gnndti import H2GnnDTI_Model

# --- 1. DUAL GPU CONFIGURATION ---
num_gpus = torch.cuda.device_count()
device0 = torch.device('cuda:0')
device1 = torch.device('cuda:1' if num_gpus > 1 else 'cuda:0')
print(f"Drugs & HGNN on {device0}, Protein encoder on {device1}")

# --- Paths ---
data_dir = '../data'
processed_dir = os.path.join(data_dir, 'processed')
splits_dir = os.path.join(data_dir, 'splits')
models_dir = os.path.join(data_dir, 'models_saved')
os.makedirs(models_dir, exist_ok=True)

# --- Hyperparameters (back to working values) ---
EPOCHS = 500
LR = 1e-4
GAMMA = 5.0
CHUNK_SIZE = 500

# -------------------- 2. LOAD DATA --------------------
print("Loading Tensors into RAM...")
# weights_only=False required for PyTorch 2.6+ when loading PyG Data objects
drug_graphs = torch.load(os.path.join(processed_dir, 'drug_graphs.pt'), weights_only=False)
prot_graphs = torch.load(os.path.join(processed_dir, 'protein_graphs.pt'), weights_only=False)
num_drugs = len(drug_graphs)
num_prots = len(prot_graphs)

# Push Drugs to GPU 0
drug_batch = Batch.from_data_list(drug_graphs).to(device0)
prot_batches = [Batch.from_data_list(prot_graphs[i:i+CHUNK_SIZE]).to(device1) 
                for i in range(0, num_prots, CHUNK_SIZE)]

train_pos_edges = torch.load(os.path.join(splits_dir, 'train_pos_edges.pt'), weights_only=False).to(device0)
test_pos_edges = torch.load(os.path.join(splits_dir, 'test_pos_edges.pt'), weights_only=False).to(device0)
ppi_edges = torch.load(os.path.join(splits_dir, 'ppi_edges.pt'), weights_only=False).to(device0)

# --- 3. DISEASE GENE WEIGHTING ---
print("Constructing Disease Gene Weights...")
prot_map = pd.read_csv(os.path.join(processed_dir, 'protein_mapping.csv'))

# Initialize weights for all proteins (Baseline weight = 1.0)
prot_weights = torch.ones(num_prots, dtype=torch.float).to(device0)
for _, row in prot_map.iterrows():
    idx = int(row['graph_index'])
    # The protein mapping file already contains the Overall Association Score from the global targets script
    ms_score = float(row.get('Overall Association Score', 0.0))
    # Formula: 1.0 + (Gamma * MS_Score). Global targets remain 1.0. High-confidence MS targets get up to 6.0.
    prot_weights[idx] = 1.0 + (GAMMA * ms_score)

# --- Global context (train + PPI, no test leakage) ---
global_context = torch.cat([train_pos_edges, ppi_edges], dim=1)
print(f"Global context edges: {global_context.shape[1]}")

# --- Negative sampling (no test leakage) ---
test_pos_set = set(zip(test_pos_edges[0].cpu().numpy(), test_pos_edges[1].cpu().numpy()))
def sample_negatives(pos_edges, num_drugs, num_prots, num_samples, exclude_set=None):
    if exclude_set is None:
        exclude_set = set()
    pos_set = set(zip(pos_edges[0].cpu().numpy(), pos_edges[1].cpu().numpy()))
    pos_set.update(exclude_set)
    neg = []
    while len(neg) < num_samples:
        u = random.randint(0, num_drugs-1)
        v = random.randint(num_drugs, num_drugs+num_prots-1)
        if (u,v) not in pos_set:
            neg.append([u,v])
            pos_set.add((u,v))
    return torch.tensor(neg, dtype=torch.long).T.to(device0)

# --- Model ---
model = H2GnnDTI_Model(
    drug_features=25, prot_features=40, d1=80, d2=20,
    num_drugs=num_drugs, num_prots=num_prots
).to(device0)
model.prot_encoder = model.prot_encoder.to(device1)

optimizer = torch.optim.Adam(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='max', factor=0.5, patience=10, threshold=0.005, min_lr=1e-6
)
scaler = torch.amp.GradScaler('cuda')

# --- Training loop (no accumulation, no weight decay) ---
best_aupr = 0.0
for epoch in range(1, EPOCHS+1):
    model.train()
    optimizer.zero_grad()
    
    num_pos = train_pos_edges.shape[1]
    neg_edges = sample_negatives(train_pos_edges, num_drugs, num_prots, num_pos)
    query_edges = torch.cat([train_pos_edges, neg_edges], dim=1)
    labels = torch.cat([torch.ones(num_pos), torch.zeros(num_pos)]).to(device0)
    
    with torch.amp.autocast('cuda'):
        logits = model(drug_batch, prot_batches, global_context, query_edges)
        prot_idxs = query_edges[1] - num_drugs
        weights = prot_weights[prot_idxs]
        loss = F.binary_cross_entropy_with_logits(logits, labels, reduction='none')
        loss = (loss * weights).mean()
    
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    
    # Validation every 5 epochs
    if epoch % 5 == 0 or epoch == 1:
        model.eval()
        with torch.no_grad():
            with torch.amp.autocast('cuda'):
                num_test = test_pos_edges.shape[1]
                test_neg = sample_negatives(train_pos_edges, num_drugs, num_prots, num_test, exclude_set=test_pos_set)
                test_queries = torch.cat([test_pos_edges, test_neg], dim=1)
                test_labels = torch.cat([torch.ones(num_test), torch.zeros(num_test)]).cpu().numpy()
                test_logits = model(drug_batch, prot_batches, global_context, test_queries)
                test_preds = torch.sigmoid(test_logits).cpu().numpy()
            
            auc = roc_auc_score(test_labels, test_preds)
            aupr = average_precision_score(test_labels, test_preds)
            print(f"Epoch {epoch:03d} | Loss: {loss.item():.4f} | AUC: {auc:.4f} | AUPR: {aupr:.4f}")
            if aupr > best_aupr:
                best_aupr = aupr
                torch.save(model.state_dict(), os.path.join(models_dir, f'h2gnndti_best_AUPR_{best_aupr:.4f}.pth'))
                print(f"  --> New best (AUPR={aupr:.4f})")
        scheduler.step(aupr)

print(f"\nTraining finished. Best AUPR: {best_aupr:.4f}")