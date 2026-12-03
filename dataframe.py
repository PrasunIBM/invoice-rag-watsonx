import pandas as pd

# std_data=[(1,'varun',30,'male','chandigarh'),
#           (2,'ravi',31,'male','delhi'),
#           (3,'pratiti',18,'female','kolkata'),
#           (4,'viju',43,'female','kolkata'),
#           (5,'prasun',51,'male','noida'),
#           (6,'arindam',53,'male','kolkata')]

df=pd.read_csv("C:/Users/PRASUNGHOSHAL/Desktop/Lession1/StudentList.csv")

print(df)

#df=pd.DataFrame(std_data,columns=['stud_id','std_name','age','sex','location'])
print(df.tail(3))
