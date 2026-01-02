from sklearn.linear_model import LinearRegression
x=[[1],[2],[3],[4],[5]]
y=[10,20,30,40,50]
model=LinearRegression()
model.fit(x,y)
hours=float(input("Enter study Hours:"))
Predicted_Marks=model.predict([[hours]])
print(f"Based On Previous Data Predicted Marks Is:{Predicted_Marks}")