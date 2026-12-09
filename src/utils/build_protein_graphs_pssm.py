import os
import glob
import pandas as pd
import numpy as np
import torch
from torch_geometric.data import Data
from Bio.PDB import PDBParser
from scipy.spatial.distance import cdist
from tqdm import tqdm
import warnings
from Bio.PDB.PDBExceptions import PDBConstructionWarning

warnings.simplefilter('ignore', PDBConstructionWarning)

input_csv = os.path.expanduser('../../data/raw/global_targets_weighted.csv')
pdb_dir = os.path.expanduser('../../data/raw/alphafold_pdbs')
pssm_dir = os.path.expanduser('../../data/raw/pssms')
output_dir = os.path.expanduser('../../data/processed')

output_tensors = os.path.join(output_dir, 'protein_graphs.pt')
output_mapping = os.path.join(output_dir, 'protein_mapping.csv')

df = pd.read_csv(input_csv)
unique_targets = df.drop_duplicates(subset=['UniProt ID']).reset_index(drop=True)

# Parse PSSM: Extract the 20 Log-Odds substitution scores
def parse_pssm(pssm_file):
    pssm_dict = {}
    with open(pssm_file, 'r') as f:
        for line in f:
            parts = line.split()
            # PSSM data lines always begin with the sequence index (integer)
            if len(parts) > 22 and parts[0].isdigit():
                res_idx = int(parts[0])
                # Columns 2 to 21 contain the 20 scores
                scores = [float(x) for x in parts[2:22]]
                # Sigmoid normalization formula: 1 / (1 + e^-x) to scale scores 0 to 1
                # This prevents exploding gradients during GNN training
                normalized_scores =[1.0 / (1.0 + np.exp(-x)) for x in scores]
                pssm_dict[res_idx] = normalized_scores
    return pssm_dict

aa_list = sorted(['ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE', 
                  'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL'])

graph_list = []
valid_uniprot_ids =[]
parser = PDBParser(QUIET=True)
contact_threshold = 8.0  

for idx, row in tqdm(unique_targets.iterrows(), total=len(unique_targets), desc="Building PSSM Contact Maps"):
    uniprot_id = row['UniProt ID']
    
    pdb_matches = glob.glob(os.path.join(pdb_dir, f"AF-{uniprot_id}-*.pdb"))
    pssm_path = os.path.join(pssm_dir, f"{uniprot_id}.pssm")
    
    if not pdb_matches or not os.path.exists(pssm_path):
        continue
        
    try:
        pssm_dict = parse_pssm(pssm_path)
        structure = parser.get_structure(uniprot_id, pdb_matches[0])
        chain = list(structure[0].get_chains())[0] 
        
        coords = []
        features =[]
        
        res_counter = 1
        for residue in chain:
            if residue.id[0] != ' ':
                continue
            if 'CA' in residue:
                coords.append(residue['CA'].get_coord())
                
                # 1. One-Hot (20 dims)
                res_name = residue.get_resname()
                one_hot =[1.0 if res_name == aa else 0.0 for aa in aa_list]
                
                # 2. Normalized PSSM (20 dims) - Default to 0.5 (neutral sigmoid) if missing
                pssm_scores = pssm_dict.get(res_counter, [0.5]*20)
                
                features.append(one_hot + pssm_scores)
                res_counter += 1
                
        if len(coords) < 10:
            continue 
            
        coords = np.array(coords)
        x_tensor = torch.tensor(features, dtype=torch.float)
        
        dist_matrix = cdist(coords, coords, metric='euclidean')
        row_indices, col_indices = np.where(dist_matrix <= contact_threshold)
        
        edge_index = np.vstack((row_indices, col_indices))
        edge_index_tensor = torch.tensor(edge_index, dtype=torch.long)
        
        data = Data(x=x_tensor, edge_index=edge_index_tensor, uniprot_id=uniprot_id)
        graph_list.append(data)
        valid_uniprot_ids.append(uniprot_id)
        
    except Exception:
        continue

torch.save(graph_list, output_tensors)

mapping_df = unique_targets[unique_targets['UniProt ID'].isin(valid_uniprot_ids)].copy()
mapping_df['graph_index'] = range(len(mapping_df))
mapping_df.to_csv(output_mapping, index=False)

print(f"\nSaved PyG Tensors: {output_tensors}")
if graph_list:
    print(f"Shape of first graph node matrix: {graph_list[0].x.shape}")
