import pandas as pd
from mrmr import mrmr_classif

# Load the data
data = pd.read_csv('train_hpv.csv')

# Extract the first column as the target variable 'y'
y = data.iloc[:, 0].values

# Extract the rest of the columns as features 'X'
X = data.iloc[:, 1:]

# Select top 100 features using mRMR
selected_features = mrmr_classif(X=X, y=y, K=100)


print(selected_features)
# Convert selected features to a DataFrame for saving
selected_features_df = pd.DataFrame(selected_features, columns=['Selected Features'])

# Save the selected features to a CSV file
selected_features_df.to_csv('selected_features.csv', index=False)

print('Selected features saved to selected_features.csv')

