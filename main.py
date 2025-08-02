# main.py

# ====================================
# MODELOS DE REGRESIÓN Y CLASIFICACIÓN
# PARA PROYECTOS DE CONSTRUCCIÓN
# ====================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, accuracy_score, classification_report

# Cargar el dataset
df = pd.read_csv("dataset_ingenieria_civil.csv")
data = df.copy()

# Imputación de valores faltantes
data["Duracion_Meses"].fillna(data["Duracion_Meses"].median(), inplace=True)
data["Costo_Materiales"].fillna(data["Costo_Materiales"].median(), inplace=True)
data["Ubicacion"].fillna(data["Ubicacion"].mode()[0], inplace=True)

# Codificación de variables categóricas
le_tipo = LabelEncoder()
le_ubi = LabelEncoder()
data["Tipo_Proyecto_Cod"] = le_tipo.fit_transform(data["Tipo_Proyecto"])
data["Ubicacion_Cod"] = le_ubi.fit_transform(data["Ubicacion"])

# Visualización: matriz de correlación
plt.figure(figsize=(10, 6))
sns.heatmap(data.corr(numeric_only=True), annot=True, cmap='coolwarm')
plt.title("Matriz de Correlación entre Variables Numéricas")
plt.show()

# -----------------------------
# MODELO DE REGRESIÓN
# -----------------------------
X_reg = data[["Area_m2", "Duracion_Meses", "Costo_Materiales", 
              "Costo_Mano_Obra", "Costo_Equipos", "Ubicacion_Cod"]]
y_reg = data["Costo_Total"]

X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)

model_reg = RandomForestRegressor(n_estimators=100, random_state=42)
model_reg.fit(X_train_r, y_train_r)
y_pred_r = model_reg.predict(X_test_r)

print("🔢 MODELO DE REGRESIÓN")
print(f"MAE:  {mean_absolute_error(y_test_r, y_pred_r):,.2f}")
print(f"RMSE: {mean_squared_error(y_test_r, y_pred_r, squared=False):,.2f}")

# -----------------------------
# MODELO DE CLASIFICACIÓN
# -----------------------------
X_clf = X_reg
y_clf = data["Tipo_Proyecto_Cod"]

X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X_clf, y_clf, test_size=0.2, random_state=42)

model_clf = RandomForestClassifier(n_estimators=100, random_state=42)
model_clf.fit(X_train_c, y_train_c)
y_pred_c = model_clf.predict(X_test_c)

print("\n🏷️ MODELO DE CLASIFICACIÓN")
print(f"Accuracy: {accuracy_score(y_test_c, y_pred_c):.2%}")
print("Reporte de Clasificación:")
print(classification_report(y_test_c, y_pred_c, target_names=le_tipo.classes_))