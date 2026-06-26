import pandas as pd
import joblib
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import LabelEncoder

rotor_df = pd.read_excel("project_parts/brake_rotor.xlsx")
caliper_df = pd.read_excel("project_parts/brake_caliper.xlsx")
fluid_df = pd.read_excel("project_parts/brake_fluid.xlsx")
pad_df = pd.read_excel("project_parts/brake_pad.xlsx")



print("\nfirst 5 rows  ")
print(rotor_df.head())
print(caliper_df.head())
print(fluid_df.head())
print(pad_df.head())

print(rotor_df.info())
print(caliper_df.info())
print(fluid_df.info())
print(pad_df.info())

df = pd.concat([rotor_df, pad_df, caliper_df, fluid_df],ignore_index=True)

df["target"] = df["Reusable"].map({ "Yes": 0, "No": 1})
print("\ntarget distributiom")
print(df["target"].value_counts)

#rotor_df = rotor_df.drop("Resuable", axis=1)

features = ["Part_Name","Mileage_km","Wear_Level","Failure_Type","Symptoms"]

x = df[features].copy()
y= df["target"]

print("Feature_shape", x.shape)
print("target_shape", y.shape)

label_encoders = {}

categorical_columns = [
    "Part_Name",
    "Wear_Level",
    "Failure_Type",
    "Symptoms"
]

for col in categorical_columns:

    encoder = LabelEncoder()

    x[col] = encoder.fit_transform(
        x[col].astype(str)
    )

    label_encoders[col] = encoder


x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.3, random_state=32, stratify=y)
print(x_train.shape)
print(x_test.shape)


from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)



svm_parameters = {
    "kernel": ["linear", "rbf", "poly"],
    "C": [0.001, 0.01, 0.1, 1, 10, 100]
}


model_1 = GridSearchCV(
    SVC(
        probability=True,
        random_state=23
    ),
    svm_parameters,
    scoring="accuracy",
    cv=5,
    n_jobs=-1
)

model_1.fit(x_train, y_train)

print("\nSVM Best Parameters:")
print(model_1.best_params_)

print("SVM Best Accuracy:")
print(model_1.best_score_)



knn_parameters = {
    "n_neighbors": [3, 5, 10, 15, 20],
    "metric": [
        "minkowski",
        "euclidean",
        "manhattan"
    ]
}

model_2 = GridSearchCV(
    KNeighborsClassifier(),
    knn_parameters,
    scoring="accuracy",
    cv=5,
    n_jobs=-1
)

model_2.fit(x_train, y_train)

print("\nKNN Best Parameters:")
print(model_2.best_params_)

print("KNN Best Accuracy:")
print(model_2.best_score_)

if model_1.best_score_ > model_2.best_score_:
    best_model = model_1.best_estimator_
    print("SVM is the winner")
else:
    best_model= model_2.best_estimator_
    print("KNN is the winner")




from sklearn import metrics
y_predicted= best_model.predict(x_test)

print("Test_accuracy :", accuracy_score(y_test,y_predicted))
print("precision  :", precision_score(y_test,y_predicted))
print("f1_score :", f1_score(y_test,y_predicted))
print("confusion_matrix :", confusion_matrix(y_test,y_predicted))
print("classification :", classification_report(y_test,y_predicted))

from sklearn.model_selection import cross_val_score
cv_scores = cross_val_score(best_model, x_train, y_train, cv=5, scoring = "accuracy")

print("5-fold_cross_validation_scores :", cv_scores)
print("cv_accuracy :",cv_scores.mean())
print("standard_Deviation :", cv_scores.std())



import joblib
joblib.dump(best_model, "brake_system_model")
joblib.dump(scaler, "brake_system_scaler ")
print("Model_system_saved")




