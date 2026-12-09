import xml.etree.ElementTree as ET
import pandas as pd
import os

# Define input and output paths
input_xml = '../../data/raw/full_database.xml'
output_dir = '../../data/raw'
output_csv = os.path.join(output_dir, 'drugbank_parsed.csv')

# Ensure output directory exists
os.makedirs(output_dir, exist_ok=True)

ns = {'db': 'http://www.drugbank.ca'}
context = ET.iterparse(input_xml, events=('end',))
interactions =[]

print("Parsing DrugBank XML... This may take a few minutes depending on your RAM.")

for event, elem in context:
    # Only process complete <drug> tags
    if elem.tag == f'{{{ns["db"]}}}drug':
        
        # 1. Filter for Small Molecules only (Biologics don't have usable SMILES for RDKit)
        drug_type = elem.get('type', '').lower()
        if drug_type != 'small molecule':
            elem.clear()
            continue

        # 2. Extract Primary DrugBank ID
        drugbank_id_elem = elem.find('db:drugbank-id[@primary="true"]', ns)
        drugbank_id = drugbank_id_elem.text if drugbank_id_elem is not None else None

        # 3. Extract Drug Name
        name_elem = elem.find('db:name', ns)
        drug_name = name_elem.text if name_elem is not None else None

        # 4. Check if Approved and extract all groups
        approved = False
        groups =[]
        groups_elem = elem.find('db:groups', ns)
        if groups_elem is not None:
            for group in groups_elem.findall('db:group', ns):
                if group.text:
                    g_text = group.text.lower()
                    groups.append(g_text)
                    if 'approved' in g_text:
                        approved = True

        # If it is not approved, or missing an ID/Name, skip it
        if not approved or not drugbank_id or not drug_name:
            elem.clear()
            continue

        # 5. Extract SMILES (Mandatory for H2GnnDTI RDKit graph generation)
        smiles = None
        calc_props = elem.find('db:calculated-properties', ns)
        if calc_props is not None:
            for prop in calc_props.findall('db:property', ns):
                kind = prop.find('db:kind', ns)
                if kind is not None and kind.text == 'SMILES':
                    val = prop.find('db:value', ns)
                    smiles = val.text if val is not None else None
                    break
        
        # Skip drug if no SMILES string is available
        if not smiles:
            elem.clear()
            continue

        # 6. Extract Targets
        for target in elem.findall('db:targets/db:target', ns):
            target_name_elem = target.find('db:name', ns)
            target_name = target_name_elem.text if target_name_elem is not None else None

            # Uniprot ID is inside the polypeptide tag
            poly = target.find('db:polypeptide', ns)
            uniprot_id = poly.get('id') if poly is not None else None

            if target_name and uniprot_id:
                interactions.append({
                    'drugbank_id': drugbank_id,
                    'drug_name': drug_name,
                    'smiles': smiles,
                    'groups': ', '.join(groups),
                    'target_name': target_name,
                    'uniprot_id': uniprot_id
                })

        # Clear the element from memory to prevent RAM overflow
        elem.clear()

# Convert to DataFrame and save
df = pd.DataFrame(interactions)

# Drop duplicates just in case multiple polypeptide chains yielded the same UniProt ID
df = df.drop_duplicates(subset=['drugbank_id', 'uniprot_id'])

df.to_csv(output_csv, index=False)
print(f"Successfully saved {len(df)} curated drug-target interactions to {output_csv}.")
print(f"Total unique FDA-approved small-molecule drugs: {df['drugbank_id'].nunique()}")
print(f"Total unique target proteins (UniProt IDs): {df['uniprot_id'].nunique()}")
