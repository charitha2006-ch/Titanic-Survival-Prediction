import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("titanic.csv")

# Select important columns
X = data[['Pclass','Sex','Age','Fare']]
y = data['Survived']

# Convert text to numbers
X['Sex'] = X['Sex'].map({'male':0,'female':1})

# Fill missing values
X['Age'].fillna(X['Age'].mean(), inplace=True)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2)

# Train model
model = DecisionTreeClassifier()
model.fit(X_train,y_train)

# Prediction
pred = model.predict(X_test)

# Accuracy
print("Accuracy:",accuracy_score(y_test,pred))
