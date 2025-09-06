import pandas as pd
import numpy as np

def normalize_and_log_transform(file_path, output_path):
    # Load the CSV file into a DataFrame
    df = pd.read_csv(file_path, index_col=0)
    
    # Normalize using Counts Per Million (CPM)
    # Compute the total counts per sample (column)
    total_counts_per_sample = df.sum(axis=0)
    
    # Compute CPM: (counts / total_counts_per_sample) * 1,000,000
    cpm = (df / total_counts_per_sample) * 1_000_000
    
    # Apply log transformation
    # Adding a small constant (e.g., 1) to avoid log(0) issues
    log_transformed_cpm = np.log2(cpm + 1)
    
    # Save the normalized and log-transformed DataFrame to a new CSV file
    log_transformed_cpm.to_csv(output_path)

# Example
input_file_path = 'filtered_gene_expression_data.csv'
output_file_path = 'normalized_log_transformed_data.csv'
normalize_and_log_transform(input_file_path, output_file_path)