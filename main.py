import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN

# Load dataset
df = pd.read_csv("data.csv")
print("Dataset Preview:")
print(df.head())

# Features
X = df[['StudyHours', 'Attendance', 'PreviousScore']]

# Scale data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply DBSCAN
model = DBSCAN(eps=1.2, min_samples=2)
df['Cluster'] = model.fit_predict(X_scaled)

print("\nClustered Data:")
print(df)

# Visualization
plt.scatter(df['StudyHours'], df['PreviousScore'], c=df['Cluster'])
plt.xlabel("Study Hours")
plt.ylabel("Previous Score")
plt.title("DBSCAN Clustering")
plt.show()