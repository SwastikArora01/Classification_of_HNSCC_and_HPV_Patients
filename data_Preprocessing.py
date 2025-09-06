import pandas as pd

def filter_genes_and_cells(file_path, output_path):
    # Load the CSV file into a DataFrame
    df = pd.read_csv(file_path, index_col=0)
    
    # Filtering genes:
    # Calculate the percentage of zeroes in each gene
    zero_percentage_per_gene = (df == 0).mean(axis=1) * 100
    
    # Keep genes where the percentage of zeroes is 80% or less
    filtered_genes = zero_percentage_per_gene[zero_percentage_per_gene <= 80].index
    df_filtered_genes = df.loc[filtered_genes]
    
    # Filtering cells:
    # Remove cells (columns) that contain only zero values
    df_filtered_cells = df_filtered_genes.loc[:, (df_filtered_genes != 0).any(axis=0)]
    
    # Save the filtered DataFrame to a new CSV file
    df_filtered_cells.to_csv(output_path)

# Example usage
input_file_path = 'gene_expression_data.csv'
output_file_path = 'filtered_gene_expression_data.csv'
filter_genes_and_cells(input_file_path, output_file_path)
