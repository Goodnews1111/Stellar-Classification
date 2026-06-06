import os
import pandas as pd 
from sklearn.ensemble import RandomForestClassifier

# 1. Locate the project directory
current_dir = os.path.dirname(os.path.abspath(__file__))
train_path = os.path.join(current_dir, 'train.csv')
test_path = os.path.join(current_dir, 'test.csv')

#Load the datasets
train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

#Isolate the features and target variable
features = ['u', 'g', 'r', 'i', 'z', 'redshift']

#Isolate the features and target variable for training and testing datasets
train_X = train_df[features]

#The target variable is the 'class' column in the training dataset
train_y = train_df['class']
test_X = test_df[features]


train_X = train_X.fillna(train_X.mean())
test_X = test_X.fillna(test_X.mean())

#Model training
model = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
model.fit(train_X, train_y)
#Model training Completed

#----Prediction----
predictions = model.predict(test_X)

#---Submission Formatting---
submission_df = pd.DataFrame({
    'id': test_df['id'] if 'id' in test_df.columns else test_df.index,
    'class': predictions
})

#Save the submission file
submission_file_path = os.path.join(current_dir, 'stellar_submission.csv')
submission_df.to_csv(submission_file_path, index=False)

print(submission_df['class'].value_counts())

print(f"\n🚀 Success! Submission file saved to: {submission_file_path}")

check_sub = pd.read_csv(submission_file_path)

print("\n=== FINAL SUBMISSION VERIFICATION ===")
print(f"Total rows in your file (excluding header): {len(check_sub)}")
print(f"File Columns: {list(check_sub.columns)}")
print("\nFirst 5 rows of your predictions:")
print(check_sub.head())
print("\nPrediction distribution check:")
print(check_sub['class'].value_counts())


