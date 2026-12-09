import pandas as pd
import numpy as np
import os

data_dir = '../../data'

# 1. Load MS-Specific Targets
ms_df = pd.read_csv(os.path.join(data_dir, 'raw', 'ms_targets_weighted.csv'))
ms_df = ms_df.drop_duplicates(subset=['UniProt ID'])

# 2. Load Global DrugBank Targets
drugbank_df = pd.read_csv(os.path.join(data_dir, 'raw', 'drugbank_parsed.csv'))
global_uniprot_ids = drugbank_df['uniprot_id'].dropna().unique()
global_df = pd.DataFrame({'UniProt ID': global_uniprot_ids})

print(f"Unique MS-Specific Targets: {len(ms_df)}")
print(f"Unique Global DrugBank Targets: {len(global_df)}")

# 3. Merge them together (OUTER MERGE - Critical Fix!)
# This keeps everything from both lists, combining them into a massive superset
merged_df = pd.merge(global_df, ms_df, on='UniProt ID', how='outer')

# 4. Assign Weights
# If a protein was in the MS list, it keeps its High Weight (e.g., 0.1 to 1.0)
# If a protein is purely a global DrugBank target, it gets 0.0
merged_df['Overall Association Score'] = merged_df['Overall Association Score'].fillna(0.0)

# Fill in missing symbols where possible
merged_df['Target Symbol'] = merged_df['Target Symbol'].fillna("GLOBAL_TARGET")
merged_df['Ensembl ID'] = merged_df['Ensembl ID'].fillna("UNKNOWN")

# Sort so MS targets are at the top, drop any unexpected duplicates
merged_df = merged_df.sort_values(by='Overall Association Score', ascending=False).drop_duplicates(subset=['UniProt ID'])

output_path = os.path.join(data_dir, 'raw', 'global_targets_weighted.csv')
merged_df.to_csv(output_path, index=False)

print(f"\n--- GLOBAL TARGET LIST GENERATED ---")
# The new total should be roughly 6,000+ targets
print(f"Total Unique Targets for Approach A: {len(merged_df)}")
print(f"Saved to: {output_path}")
