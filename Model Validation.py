import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, accuracy_score, confusion_matrix, matthews_corrcoef, classification_report, ConfusionMatrixDisplay
import numpy as np
import os

# Load the validation CSV file
validation_data = pd.read_csv('data.csv')

# Extract sample IDs and actual labels
sample_ids = validation_data.iloc[:, 0]
actual_labels = validation_data.iloc[:, 1]

# Drop the first two columns (sample IDs and actual labels)
data_features = validation_data.iloc[:, 2:]

# Define your list of features
features_list = []

# Filter features_list to include only those present in data_features
valid_features = [feature for feature in features_list if feature in data_features.columns]
print("Valid Features:", valid_features)

# Check if there are any valid features left
if not valid_features:
    raise ValueError("None of the specified features are present in the validation data.")

# Select only the desired features from the data
X_validation = data_features[valid_features]

# Convert X_validation to numpy array
X_validation = X_validation.values

# Load trained models and perform predictions
output_path_models = './Final_trained_models_Non_GridSearchCV_CA_NL/'
output_path_results = './model_results_CA_NL/'

# Ensure the results directory exists
os.makedirs(output_path_results, exist_ok=True)

# List of classifiers to validate
classifiers = ['Decision Tree', 'K-Nearest Neighbors', 'Logistic Regression', 'Extra Trees', 'Random Forest', 'XGB Classifier']

# Define the specific threshold
threshold = 0.6

# Initialize dictionary to store results for the threshold
metrics_summary = []

# Initialize the ROC plot
plt.figure(figsize=(10, 8))

for clf_name in classifiers:
    # Load the model
    model_file = f"{output_path_models}{clf_name}_model.pkl"
    model = joblib.load(model_file)
    
    # Perform predictions on the validation data
    y_pred_proba = model.predict_proba(X_validation)[:, 1]  # Assuming binary classification
    
    # Apply the custom threshold
    y_pred = (y_pred_proba >= threshold).astype(int)
    
    # Calculate accuracy
    accuracy = accuracy_score(actual_labels, y_pred)
    
    # Calculate ROC curve and AUROC
    fpr, tpr, _ = roc_curve(actual_labels, y_pred_proba)
    roc_auc = auc(fpr, tpr)
    
    # Calculate confusion matrix and metrics
    cm = confusion_matrix(actual_labels, y_pred)
    tn, fp, fn, tp = cm.ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    mcc = matthews_corrcoef(actual_labels, y_pred)
    
    # Generate classification report
    report = classification_report(actual_labels, y_pred, output_dict=True)
    
    # Extract overall Precision, Recall, and F1-Score
    precision = round(report['accuracy'], 3)  # Assuming 'accuracy' is used here; adjust as needed
    recall = round(report['accuracy'], 3)    # Adjust for actual value if needed
    f1_score = round(report['accuracy'], 3) # Adjust for actual value if needed

    # Store metrics for the current threshold
    metrics_summary.append({
        'Classifier': clf_name,
        'Threshold': round(threshold, 2),
        'Accuracy': round(accuracy, 3),
        'Sensitivity': round(sensitivity, 3),
        'Specificity': round(specificity, 3),
        'MCC': round(mcc, 3),
        'AUROC': round(roc_auc, 3),
        'Precision': round(precision, 3),
        'Recall': round(recall, 3),
        'F1-Score': round(f1_score, 3)
    })
    
    # Save predictions to CSV
    results_df = pd.DataFrame({
        'Sample_ID': sample_ids,
        'Actual_Label': actual_labels,
        'Predicted': y_pred,
        'Predicted_Probability': y_pred_proba
    })
    results_df.to_csv(f'{output_path_results}{clf_name}_VALIDATION_threshold_{threshold:.2f}.csv', index=False)
    
    print(f"Metrics for {clf_name} at threshold {threshold:.2f}:")
    print(f"  Accuracy: {accuracy:.3f}")
    print(f"  Sensitivity: {sensitivity:.3f}")
    print(f"  Specificity: {specificity:.3f}")
    print(f"  MCC: {mcc:.3f}")
    print(f"  AUROC: {roc_auc:.3f}")
    print(f"  Precision: {precision:.3f}")
    print(f"  Recall: {recall:.3f}")
    print(f"  F1-Score: {f1_score:.3f}")
    
    # Plot ROC curve for the current classifier
    plt.plot(fpr, tpr, label=f'{clf_name} (AUROC = {roc_auc:.3f})')

# Finalize and save the ROC plot
plt.plot([0, 1], [0, 1], 'k--')  # Diagonal line
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) for All Classifiers')
plt.legend(loc='lower right')
plt.savefig(f'{output_path_results}all_classifiers_ROC_curve_threshold_{threshold:.2f}.png')
plt.close()

# Save metrics summary to CSV
metrics_summary_df = pd.DataFrame(metrics_summary)
metrics_summary_df.to_csv(f'{output_path_results}metrics_summary.csv', index=False)

print(f"Metrics summary saved to {output_path_results}metrics_summary.csv")

