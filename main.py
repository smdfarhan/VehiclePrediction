 # ============================================
# 🚗 VEHICLE PRICE PREDICTION SYSTEM
# ============================================

# 1️⃣ Importing Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ============================================
# 2️⃣ Load Dataset
# ============================================
df = pd.read_csv(r"C:\Users\smdma\OneDrive\Desktop\kcd project\vehicle_price_prediction\dataset.csv")
print("✅ Dataset Loaded Successfully!")
print("Shape of data:", df.shape)

# ============================================
# 3️⃣ Basic Data Exploration
# ============================================
print("\n📊 Columns in the dataset:")
print(df.columns.tolist())

print("\n🔍 Checking for missing values:")
print(df.isnull().sum())

print("\n🧾 Summary statistics:")
print(df.describe())

# ============================================
# 4️⃣ Data Cleaning
# ============================================
# Drop rows where 'price' is missing
df = df.dropna(subset=['price'])

# Fill other missing values with 'Unknown' or median (for numeric)
for col in df.columns:
    if df[col].dtype == 'object':
        df[col].fillna('Unknown', inplace=True)
    else:
        df[col].fillna(df[col].median(), inplace=True)

# ============================================
# 5️⃣ Feature Selection
# ============================================
# We’ll use relevant columns for prediction
features = [
    'make', 'model', 'year', 'engine', 'cylinders', 'fuel',
    'mileage', 'transmission', 'trim', 'body', 'doors',
    'exterior_color', 'interior_color', 'drivetrain'
]
target = 'price'

df = df[features + [target]]

# ============================================
# 6️⃣ Encode Categorical Variables
# ============================================
label_encoders = {}
for col in df.select_dtypes(include='object').columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    label_encoders[col] = le

# ============================================
# 7️⃣ Split Data into Train/Test
# ============================================
X = df.drop('price', axis=1)
y = df['price']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\n📂 Training samples:", X_train.shape[0])
print("📂 Testing samples:", X_test.shape[0])

# ============================================
# 8️⃣ Model Training — Random Forest Regressor
# ============================================
model = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)
model.fit(X_train, y_train)

print("\n🚀 Model training complete!")

# ============================================
# 9️⃣ Model Evaluation
# ============================================
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\n📈 MODEL PERFORMANCE:")
print(f"Mean Absolute Error: {mae:.2f}")
print(f"Root Mean Squared Error: {rmse:.2f}")
print(f"R² Score: {r2:.3f}")

# ============================================
# 🔟 Feature Importance Visualization
# ============================================
plt.figure(figsize=(10, 6))
importances = model.feature_importances_
indices = np.argsort(importances)[::-1]
plt.bar(range(len(importances)), importances[indices])
plt.xticks(range(len(importances)), [X.columns[i] for i in indices], rotation=90)
plt.title("🔧 Feature Importance for Vehicle Price Prediction")
plt.tight_layout()
plt.show()

# ============================================
# 1️⃣1️⃣ Example Prediction
# ============================================
print("\n🔮 Example Prediction:")
sample = X_test.iloc[0:1]
predicted_price = model.predict(sample)[0]
print("Vehicle features:\n", sample)
print(f"\n💰 Predicted Price: ${predicted_price:,.2f}")
