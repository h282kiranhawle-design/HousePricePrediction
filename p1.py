from sklearn.preprocessing import LabelEncoder
import pandas as pd
df=pd.read_csv("student_data_label.csv")
df_label=df.copy()
le=LabelEncoder()
df_label['Gender_Encoded']=le.fit_transform(df_label['Gender'])
df_label['Mode_Encoded']=le.fit_transform(df_label['Study_Mode'])
print("\n Label Encoded Data:")
print(df_label[['Study_Hours','Attendance','Gender','Gender_Encoded','Study_Mode','Mode_Encoded','Marks']])

