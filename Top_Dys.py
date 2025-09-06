import pandas as pd
import numpy as np
from scipy.stats import ttest_ind

# List of genes to analyze
gene_list = []

# Load the dataset
# Replace 'your_dataset.csv' with the path to your actual dataset file
df = pd.read_csv('your_data.csv')

# Filter the DataFrame to include only the genes of interest
genes = [gene for gene in gene_list if gene in df.columns]
df_filtered = df[['hpv'] + genes]

# Separate the data based on the 'hpv' column
df_hpvs = df_filtered[df_filtered['hpv'] == 1]
df_hpvs0 = df_filtered[df_filtered['hpv'] == 0]

# Calculate the mean expression levels of each gene for hpv == 1 and hpv == 0
mean_hpvs = df_hpvs[genes].mean()
mean_hpvs0 = df_hpvs0[genes].mean()

# Calculate log fold change (or other relevant metric) for gene regulation
log_fold_change = np.log2(mean_hpvs / mean_hpvs0)

# Find top 5 upregulated and 5 downregulated genes
upregulated_genes = log_fold_change.nlargest(5).index
downregulated_genes = log_fold_change.nsmallest(5).index

# Prepare results DataFrame
results = pd.DataFrame({
    'Gene': list(upregulated_genes) + list(downregulated_genes),
    'Regulation': ['Upregulated'] * len(upregulated_genes) + ['Downregulated'] * len(downregulated_genes),
    'Mean (hpv=1)': pd.concat([df_hpvs[upregulated_genes].mean(), df_hpvs[downregulated_genes].mean()]),
    'Mean (hpv=0)': pd.concat([df_hpvs0[upregulated_genes].mean(), df_hpvs0[downregulated_genes].mean()]),
    'Mean Difference': pd.concat([df_hpvs[upregulated_genes].mean() - df_hpvs0[upregulated_genes].mean(),
                                  df_hpvs[downregulated_genes].mean() - df_hpvs0[downregulated_genes].mean()]),
})

# Perform T-tests
t_stat_upregulated, p_val_upregulated = ttest_ind(
    df_hpvs[upregulated_genes], df_hpvs0[upregulated_genes], axis=0, equal_var=False
)
t_stat_downregulated, p_val_downregulated = ttest_ind(
    df_hpvs[downregulated_genes], df_hpvs0[downregulated_genes], axis=0, equal_var=False
)

# Add T-statistic and P-value to results
results['T-statistic'] = pd.Series(np.concatenate([t_stat_upregulated, t_stat_downregulated]), 
                                  index=results['Gene'])
results['P-value'] = pd.Series(np.concatenate([p_val_upregulated, p_val_downregulated]), 
                               index=results['Gene'])

# Save results to CSV
results.to_csv('gene_expression_analysis_results.csv', index=False)

print("Analysis completed and results saved to 'gene_expression_analysis_results.csv'")

