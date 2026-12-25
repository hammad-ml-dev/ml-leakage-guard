import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

df = pd.read_csv("patient_gene_expression.csv")
X = df.drop(columns=["patient_id", "responds_to_treatment"])
y = df["responds_to_treatment"]
selector = SelectKBest(score_func=f_classif, k=25)
X_top = selector.fit_transform(X, y)
X_train, X_test, y_train, y_test = train_test_split(X_top, y, test_size=0.2, random_state=0)
model = LogisticRegression(max_iter=2000)
model.fit(X_train, y_train)
print(roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]))
