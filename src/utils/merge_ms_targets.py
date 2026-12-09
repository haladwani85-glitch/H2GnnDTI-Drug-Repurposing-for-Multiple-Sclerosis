import pandas as pd
import numpy as np
import requests
import os

# 1. Define Exact Input Paths
ot_path = '../../data/raw/OT-MONDO_0005301-associated-targets-4_25_2026-v26_03.tsv'
dis_path = '../../data/raw/search_result_C0026769.tsv'

output_dir = '../../data/raw'
output_path = os.path.join(output_dir, 'ms_targets_weighted.csv')
os.makedirs(output_dir, exist_ok=True)

print("Loading Open Targets and DisGeNET databases...")

# 2. Process Open Targets Data
ot_df = pd.read_csv(ot_path, sep='\t')
# Map based on your exact column names
ot_df = ot_df.rename(columns={'symbol': 'Target Symbol', 'globalScore': 'OT_Score'})
ot_df = ot_df[['Target Symbol', 'OT_Score']]

# 3. Process DisGeNET Data
dis_df = pd.read_csv(dis_path, sep='\t')
# Map based on your exact column names
dis_df = dis_df.rename(columns={'Gene': 'Target Symbol', 'score': 'DisGeNET_Score'})
dis_df = dis_df[['Target Symbol', 'DisGeNET_Score']]

# 4. Merge DataFrames on 'Target Symbol'
print("Merging datasets on Target Symbol...")
merged_df = pd.merge(ot_df, dis_df, on='Target Symbol', how='outer')

# 5. Calculate Overall Association Score
merged_df['OT_Score'] = pd.to_numeric(merged_df['OT_Score'], errors='coerce').fillna(0.0)
merged_df['DisGeNET_Score'] = pd.to_numeric(merged_df['DisGeNET_Score'], errors='coerce').fillna(0.0)

# Max score guarantees that targets highly confident in one database aren't penalized by the other
merged_df['Overall Association Score'] = merged_df[['OT_Score', 'DisGeNET_Score']].max(axis=1)

# 6. Bulk Fetch Missing UniProt & Ensembl IDs via MyGene.info API
unique_symbols = merged_df['Target Symbol'].dropna().unique().tolist()
print(f"Fetching UniProt and Ensembl IDs for {len(unique_symbols)} unique genes...")

api_url = "https://mygene.info/v3/query"
mapping_dict = {}

# We chunk into batches of 1000 to comply with API limits
batch_size = 1000
for i in range(0, len(unique_symbols), batch_size):
    batch = unique_symbols[i:i+batch_size]
    
    # Use POST request for bulk queries
    data = {
        'q': ','.join(batch),
        'scopes': 'symbol',
        'fields': 'uniprot,ensembl.gene',
        'species': 'human'
    }
    
    try:
        response = requests.post(api_url, data=data).json()
        
        for item in response:
            if 'notfound' in item:
                continue
                
            symbol = item.get('query')
            uniprot_id = np.nan
            ensembl_id = np.nan
            
            # Extract UniProt ID (Swiss-Prot is the gold standard, manually curated dataset)
            if 'uniprot' in item and 'Swiss-Prot' in item['uniprot']:
                up = item['uniprot']['Swiss-Prot']
                uniprot_id = up[0] if isinstance(up, list) else up
                
            # Extract Ensembl ID
            if 'ensembl' in item:
                ens = item['ensembl']
                if isinstance(ens, list):
                    ensembl_id = ens[0].get('gene', np.nan)
                elif isinstance(ens, dict):
                    ensembl_id = ens.get('gene', np.nan)
                    
            # Save to mapping dictionary
            if symbol not in mapping_dict:
                mapping_dict[symbol] = {'UniProt ID': uniprot_id, 'Ensembl ID': ensembl_id}
                
    except Exception as e:
        print(f"Warning: Failed to fetch batch {i}. Error: {e}")

# 7. Apply the mapped IDs back to the DataFrame
merged_df['UniProt ID'] = merged_df['Target Symbol'].map(lambda x: mapping_dict.get(x, {}).get('UniProt ID'))
merged_df['Ensembl ID'] = merged_df['Target Symbol'].map(lambda x: mapping_dict.get(x, {}).get('Ensembl ID'))

# 8. Final Cleanup
# Drop targets that do not have a UniProt ID, as we cannot build AlphaFold 3D graphs without them
final_df = merged_df.dropna(subset=['UniProt ID']).copy()

# Keep only the exact requested fields
final_df = final_df[['Ensembl ID', 'UniProt ID', 'Target Symbol', 'Overall Association Score']]

# Sort by highest score first, drop duplicate UniProt entries
final_df = final_df.sort_values(by='Overall Association Score', ascending=False).drop_duplicates(subset=['UniProt ID'])

# --- NEW LOGGING SNIPPET ---
# Identify which genes were dropped because they lacked a UniProt ID
missed_df = merged_df[merged_df['UniProt ID'].isna()].copy()

# Save the missed genes to a separate CSV for your thesis documentation
missed_path = os.path.join(output_dir, 'ms_targets_unmapped.csv')
missed_df[['Target Symbol', 'OT_Score', 'DisGeNET_Score', 'Overall Association Score']].to_csv(missed_path, index=False)

print(f"Logged {len(missed_df)} unmapped genes to {missed_path} for methodology documentation.")
# ---------------------------
# Save output
final_df.to_csv(output_path, index=False)
print(f"\n--- SUCCESS ---")
print(f"Saved {len(final_df)} MS targets to {output_path}.")
print(f"Top 5 MS Targets by Confidence:\n{final_df.head(5).to_string(index=False)}")