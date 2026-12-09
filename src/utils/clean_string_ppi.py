import pandas as pd
import os

# 1. Define Paths
input_txt = '../../data/raw/9606.protein.links.v12.0.txt'
output_csv = '../../data/raw/string_ppi_high_conf.csv'

print("Loading raw STRING PPI network... (This is a large file, it may take a minute)")

# 2. Load the STRING text file
# STRING database files are space-separated
df = pd.read_csv(input_txt, sep=' ')

initial_count = len(df)
print(f"Original interaction count: {initial_count:,}")

# 3. Filter for High Confidence (combined_score > 700)
# Note: STRING scores are natively scaled 0 to 1000 in this file
filtered_df = df[df['combined_score'] >= 700].copy()
high_conf_count = len(filtered_df)
print(f"High-confidence interaction count (>= 700): {high_conf_count:,}")
print(f"Removed {initial_count - high_conf_count:,} low-confidence/noisy edges.")

# 4. Clean the Protein IDs
# Remove the '9606.' taxon prefix so we are left with pure ENSP IDs (Ensembl Protein IDs)
print("Stripping '9606.' taxonomy prefix from protein IDs...")
filtered_df['protein1'] = filtered_df['protein1'].str.replace('9606.', '', regex=False)
filtered_df['protein2'] = filtered_df['protein2'].str.replace('9606.', '', regex=False)

# 5. Normalize the scores to a 0.0 - 1.0 range (Optional but highly recommended for Neural Networks)
# This prevents exploding gradients when we feed this into the H2GnnDTI model later
filtered_df['normalized_score'] = filtered_df['combined_score'] / 1000.0

# 6. Save the clean dataset
filtered_df.to_csv(output_csv, index=False)
print(f"\n--- SUCCESS ---")
print(f"Saved clean PPI network to: {output_csv}")
print("Preview:")
print(filtered_df.head())