
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import StackingRegressor
import matplotlib.pyplot as plt

print("===== Crop Yield Prediction System =====")

data = pd.read_csv('data/crop_yield.csv')
print("Dataset shape:", data.shape)

# Preprocessing
data = pd.get_dummies(data, columns=['Crop','Season','State'])
data.fillna(0, inplace=True)

X = data.drop('Yield', axis=1)
y = data['Yield']

scaler = StandardScaler()
X = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42)

models = {
    "Random Forest": RandomForestRegressor(n_estimators=100),
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(),
    "Neural Network": MLPRegressor(hidden_layer_sizes=(100,50),max_iter=500)
}

stack = StackingRegressor(
    estimators=[('rf',models["Random Forest"]),('lr',models["Linear Regression"])],
    final_estimator=GradientBoostingRegressor()
)
models["Stacked Model"] = stack

results_text = ""

for name, model in models.items():
    model.fit(X_train,y_train)
    preds = model.predict(X_test)

    mae = mean_absolute_error(y_test,preds)
    mse = mean_squared_error(y_test,preds)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test,preds)

    results_text += f"Model: {name}\n"
    results_text += f"MAE: {mae}\nMSE: {mse}\nRMSE: {rmse}\nR2: {r2}\n"
    results_text += "-"*40 + "\n"

    print(results_text)

with open("results/output.txt","w") as f:
    f.write(results_text)

plt.figure(figsize=(10,5))
plt.plot(preds,label="Predicted")
plt.legend()
plt.title("Prediction Graph")
plt.savefig("results/graph.png")

print("Execution completed")
