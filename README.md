# 🧬 Classification of HNSCC and HPV Patients Using Single-Cell Transcriptomic Data  

This project focuses on the application of **supervised machine learning techniques** for the classification of **Head and Neck Squamous Cell Carcinoma (HNSCC)** and **HPV subtypes (HPV+ / HPV−)** using **single-cell RNA sequencing (scRNA-seq) data**.  

By leveraging data preprocessing, feature selection, and multiple machine learning models, the study aims to identify key molecular signatures, classify patient subgroups, and advance precision oncology approaches.  

---

## 🚀 Objectives
- To evaluate supervised machine learning models for accurate classification of HNSCC and HPV subtypes.  
- To apply feature selection techniques (mRMR) for high-dimensional scRNA-seq data.  
- To identify top dysregulated genes differentiating **Cancer vs Normal** and **HPV+ vs HPV−** patients.  
- To benchmark models based on performance metrics such as **Accuracy, AUROC, MCC, Sensitivity, Specificity, Precision, and F1-score**.  

---

## 📊 Dataset
- **Source:** [GSE181919 - NCBI GEO](https://www.ncbi.nlm.nih.gov/geo/)  
- **Samples:**  
  - 20 Primary HNSCC samples (13 HPV−, 7 HPV+)  
  - 9 Normal tissue samples  
- **Final Groups:**  
  - Cancer vs Normal  
  - HPV+ vs HPV−  

---

## 🧩 Workflow of the Project  

1. **Data Collection**  
   - Single-cell RNA-seq dataset (GSE181919) retrieved from NCBI GEO.  

2. **Data Preprocessing**  
   - Removal of genes with no mapped reads in >80% of cells.  
   - Elimination of zero-value cells.  
   - Result: 3,456 genes retained.  

3. **Normalization**  
   - Counts per Million (CPM) normalization.  
   - Log-transformation applied for data comparability.  

4. **Feature Selection (mRMR Algorithm)**  
   - Top **100 most relevant genes** selected for each task:  
     - HNSCC vs Normal  
     - HPV+ vs HPV−  

5. **Identification of Dysregulated Genes**  
   - T-tests applied to compare expression between groups.  
   - **Top 10 dysregulated genes** reported (5 upregulated, 5 downregulated).  

6. **Model Training**  
   - Models applied: **Decision Tree, Random Forest, Extra Trees, K-Nearest Neighbor (KNN), Logistic Regression, XGBoost**.  
   - Evaluation using 5-fold cross-validation.  

7. **Model Validation**  
   - Performance assessed using metrics:  
     - Accuracy, AUROC, MCC, Precision, Sensitivity, Specificity, F1-score.  

8. **Results & Best Model Selection**  
   - **XGBoost** identified as the best-performing model:  
     - AUROC = **0.998** (Cancer vs Normal)  
     - AUROC = **0.983** (HPV+ vs HPV−)  
   - Confusion matrices & ROC curves included in report.  

---

## 📈 Results Overview
- **Top Dysregulated Genes Identified** (Cancer vs Normal, HPV+ vs HPV−).  
- **Best Classifier:** XGBoost.  
- **Performance Highlights:**  
  - High AUROC values across both classification tasks.  
  - Consistent robustness across validation sets.  

---

## 🛠️ Tech Stack
- **Language:** Python 3.x  
- **Libraries:**  
  - `numpy`, `pandas` – Data processing  
  - `scanpy` – scRNA-seq preprocessing  
  - `sklearn` – ML models & metrics  
  - `xgboost` – XGBoost classifier  
  - `matplotlib`, `seaborn` – Visualization  

---

## 📌 Conclusion
Accurate classification of HNSCC and HPV patients using **single-cell transcriptomics** is vital for personalized medicine. This project demonstrates that **machine learning methods, particularly XGBoost**, can achieve high classification accuracy and provide insights into key gene expression patterns.