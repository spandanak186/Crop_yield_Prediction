
# Crop Yield Prediction and Climate Impact Assessment

## Overview
This project implements machine learning models to predict crop yields using environmental and agricultural inputs.

## Features
- Data preprocessing and cleaning
- Feature engineering using categorical encoding
- Multiple ML models (RF, LR, DT, NN, Stacking)
- Model evaluation using MAE, MSE, RMSE, R2
- Visualization and reporting

## Dataset
Includes crop production data across multiple states and years.

## Workflow
1. Load dataset
2. Preprocess data
3. Train models
4. Evaluate performance
5. Generate reports

## Results
Performance metrics stored in results/output.txt

## QA Perspective
This project was not only developed but also tested to ensure model reliability and accuracy.

### Testing Activities:
- Validated dataset integrity (missing values, duplicates)
- Tested model performance using evaluation metrics (MAE, MSE, RMSE, R²)
- Compared multiple models for accuracy
- Verified predictions with sample inputs

### QA Contribution:
- Ensured data quality before training
- Identified inconsistencies in dataset
- Validated output results against expected behavior

  ## Testing Evidence
- Multiple models tested (Random Forest, Linear Regression, Decision Tree, Neural Network)
- Performance metrics evaluated and compared
- Output results stored in results/output.txt
- Edge cases tested with varying input values

## Future Improvements
- Add deep learning models
- Deploy as web app
