import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score, precision_score, recall_score
import warnings
warnings.filterwarnings('ignore')

# --- Load data ---
bank_df = pd.read_csv('UniversalBank.csv')

# drop unused columns
bank_df = bank_df.drop(['ID','ZIP Code'], axis=1)

# target distribution plot
sns.countplot(x='Personal Loan', data=bank_df)
plt.title('Distribution of Personal Loan')
plt.show()

# correlation heatmap
plt.figure(figsize=(12,10))
sns.heatmap(bank_df.corr(), annot=True, cmap='coolwarm')
plt.title('Correlation Matrix')
plt.show()

# --- Features / target ---
X = bank_df.drop('Personal Loan', axis=1)
y = bank_df['Personal Loan']

# --- Train / test split ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# --- Scaling ---
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# --- Build MLP (scikit-learn) ---
hidden_layers = (250, 500, 500, 500, 250)

mlp = MLPClassifier(
    hidden_layer_sizes=hidden_layers,
    activation='relu',
    solver='adam',
    alpha=1e-4,
    learning_rate='adaptive',
    max_iter=200,
    early_stopping=True,
    validation_fraction=0.2,
    n_iter_no_change=10,
    random_state=42
)

# --- Train ---
mlp.fit(X_train_scaled, y_train)

# --- Plot training loss ---
plt.figure(figsize=(15,8))
plt.plot(mlp.loss_curve_, label='train_loss')

if hasattr(mlp, 'validation_scores_') and len(mlp.validation_scores_) > 0:
    val_loss_like = [1 - v for v in mlp.validation_scores_]
    plt.plot(val_loss_like, label='val_loss_like')

plt.title('Model Loss / Validation (MLP)')
plt.ylabel('loss / (1 - val_acc)')
plt.legend(loc='upper right')
plt.savefig('modelloss.png', facecolor='w', bbox_inches='tight')
plt.show()

# --- Predictions & evaluation ---
predictions = mlp.predict(X_test_scaled)

f1_test = f1_score(y_test, predictions)
prec = precision_score(y_test, predictions)
rec = recall_score(y_test, predictions)
acc = accuracy_score(y_test, predictions)

print(f"F1 Score: {f1_test:.4f}.")
print(f"Precision: {prec:.4f}.")
print(f"Recall: {rec:.4f}.")
print(f"Accuracy: {acc:.4f}.")

conf_mat = confusion_matrix(y_test, predictions)
plt.figure(figsize=(10,8))
sns.heatmap(conf_mat, annot=True, cbar=False, fmt='d')
plt.title('Confusion Matrix')
plt.savefig('conf_matrix.png', facecolor='w', bbox_inches='tight')
plt.show()

print("\nClassification report:\n")
print(classification_report(y_test, predictions))
