import json, os, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,confusion_matrix
BASE=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
df=pd.read_excel(os.path.join(BASE,"data","arrhythmia.xlsx"))
features=["heart_rate","pr_interval","qrs_duration","qt_interval","rr_variability","st_elevation","patient_age","bmi"]
X=df[features].astype(float); y=df["arrhythmia"].astype(int)
a,b,c,d=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
s=StandardScaler(); a=s.fit_transform(a); b=s.transform(b)
model=MLPClassifier(hidden_layer_sizes=(12,6),max_iter=500,random_state=42,early_stopping=True,validation_fraction=.15,n_iter_no_change=25)
model.fit(a,c); p=model.predict_proba(b)[:,1]; pred=(p>=.5).astype(int)
metrics={"accuracy":float(accuracy_score(d,pred)),"precision":float(precision_score(d,pred)),"recall":float(recall_score(d,pred)),"f1":float(f1_score(d,pred)),"roc_auc":float(roc_auc_score(d,p))}
out={"features":features,"mean":s.mean_.tolist(),"scale":s.scale_.tolist(),"weights":[w.tolist() for w in model.coefs_],"biases":[x.tolist() for x in model.intercepts_],"metrics":metrics,"threshold":.5}
with open(os.path.join(BASE,"model","model.json"),"w",encoding="utf-8") as f: json.dump(out,f,ensure_ascii=False,indent=2)
print(metrics)
