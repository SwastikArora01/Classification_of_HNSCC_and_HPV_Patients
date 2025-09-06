import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, learning_curve
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc, RocCurveDisplay, matthews_corrcoef, accuracy_score, ConfusionMatrixDisplay
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, BaggingClassifier, StackingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
import joblib
import matplotlib.pyplot as plt

# Create directory if it doesn't exist
output_path_models = './Final_trained_models_Non_GridSearchCV_CA_NL_new/'
os.makedirs(output_path_models, exist_ok=True)

# Load data
data = pd.read_csv('test.csv')

# Extract labels and features
labels = data.iloc[:, 0].values  # First column is labels
data = data.drop(columns=data.columns[0])  # Drop the label column

# Transpose the data to match the format
data = data.T

# Set the labels as the column headers
data.columns = labels

# Define the list of features (genes)
features = []

# Filter features to include only those present in the data
features = [feature for feature in features if feature in data.index]

# Select only the desired features from the data
X = data.loc[features].T.values  # Transpose to get features in columns
y = labels  # Labels are already extracted

# Splitting data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Define classifiers
classifiers = {
    'Decision Tree': DecisionTreeClassifier(),
    'K-Nearest Neighbors': KNeighborsClassifier(),
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Extra Trees': ExtraTreesClassifier(),
    'Random Forest': RandomForestClassifier(),
    'XGB Classifier': XGBClassifier(eval_metric='logloss')
}

# Dictionary to store trained models
trained_models = {}

# Dictionary to store AUROC scores
auroc_scores = {}

# List to store metrics for CSV
metrics_list = []

# Define custom threshold
threshold = 0.8

# Function to evaluate models
def evaluate_model(pipeline, X_train, y_train, X_test, y_test, clf_name):
    # Fit the pipeline on the training data
    pipeline.fit(X_train, y_train)
    
    # Store trained model
    trained_models[clf_name] = pipeline
    
    # Predictions and evaluation on test set
    y_pred_proba = pipeline.predict_proba(X_test)
    
    # Binarize the output for multiclass ROC
    y_test_bin = label_binarize(y_test, classes=np.unique(y_test))
    n_classes = y_test_bin.shape[1]
    
    # Initialize lists to store metrics
    fpr_list = []
    tpr_list = []
    roc_auc_list = []

    for i in range(n_classes):
        fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_pred_proba[:, i])
        roc_auc = auc(fpr, tpr)
        fpr_list.append(fpr)
        tpr_list.append(tpr)
        roc_auc_list.append(roc_auc)
    
    # Calculate mean ROC AUC score
    mean_roc_auc = np.mean(roc_auc_list)
    auroc_scores[clf_name] = round(mean_roc_auc, 2)
    
    # Calculate MCC score
    y_pred = pipeline.predict(X_test)
    mcc = matthews_corrcoef(y_test, y_pred)
    
    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)
    
    # Calculate confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    
    # Compute sensitivity and specificity
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)  # Handle cases where cm is not binary
    sensitivity = round(tp / (tp + fn), 2) if (tp + fn) > 0 else 0
    specificity = round(tn / (tn + fp), 2) if (tn + fp) > 0 else 0
    
    # Save the classification report
    report_dict = classification_report(y_test, y_pred, output_dict=True, zero_division=0)  # Set zero_division here
    
    # Overall precision, recall, and F1-score
    overall_precision = round(report_dict['macro avg']['precision'], 3)
    overall_recall = round(report_dict['macro avg']['recall'], 3)
    overall_f1 = round(report_dict['macro avg']['f1-score'], 3)
    
    # Append only the overall metrics
    metrics_list.append({
        'Classifier': clf_name,
        'Label': 'Overall',
        'Precision': overall_precision,
        'Recall': overall_recall,
        'F1-Score': overall_f1,
        'Sensitivity': round(sensitivity, 3),
        'Specificity': round(specificity, 3),
        'Accuracy': round(accuracy, 3),
        'MCC': round(mcc, 3),
        'AUROC': round(auroc_scores[clf_name], 3)  # Include AUROC score
    })
    
    # Save the predicted probabilities, actual labels, and predicted labels
    results_df = pd.DataFrame({
        'Actual': y_test,
        'Predicted': y_pred,
        'Predicted_Probability': y_pred_proba.max(axis=1)  # Get the highest probability as a representative score
    })
    results_df.to_csv(f'{output_path_models}{clf_name}_predictions.csv', index=False)
    
    # Plot ROC Curves for each class
    plt.figure()
    for i in range(n_classes):
        plt.plot(fpr_list[i], tpr_list[i], label=f'Class {i} (AUC = {roc_auc_list[i]:.2f})')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.title(f'ROC Curves - {clf_name}')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.legend(loc='best')
    plt.savefig(f'{output_path_models}{clf_name}_roc_curve.png')
    plt.close()
    
    # Plot Confusion Matrix
    ConfusionMatrixDisplay(confusion_matrix=cm).plot(cmap=plt.cm.Blues)
    plt.title(f'Confusion Matrix - {clf_name}')
    plt.savefig(f'{output_path_models}{clf_name}_confusion_matrix.png')
    plt.close()

# Loop through each classifier
for clf_name, clf in classifiers.items():
    # Build a pipeline with scaler and classifier for each classifier
    steps = [('scaler', StandardScaler()), ('clf', clf)]
    pipeline = Pipeline(steps)
    
    # Evaluate the model
    evaluate_model(pipeline, X_train, y_train, X_test, y_test, clf_name)

# Save metrics to CSV
metrics_df = pd.DataFrame(metrics_list)
metrics_df.to_csv(f'{output_path_models}model_metrics.csv', index=False)

# Save all models
for clf_name, model in trained_models.items():
    joblib.dump(model, f'{output_path_models}{clf_name}_model.pkl')

