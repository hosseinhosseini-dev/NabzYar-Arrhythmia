import json, os, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score, f1_score, confusion_matrix

DATA = "data/arrhythmia.xlsx"
OUT = "model/model.json"
FEATURES = ["qt_interval","p_wave_amplitude","t_wave_inversion","lf_hf_ratio","blood_pressure_sys","blood_pressure_dia"]

df = pd.read_excel(DATA)
X, y = df[FEATURES].astype(float), df["arrhythmia"].astype(int)
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=.20,stratify=y,random_state=42)

models, probs = [], []
for seed in range(10):
    m = Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", MLPClassifier(hidden_layer_sizes=(16,8), activation="relu",
            solver="adam", alpha=.001, max_iter=1500, early_stopping=True,
            validation_fraction=.15, n_iter_no_change=30, random_state=seed))
    ])
    m.fit(X_train,y_train)
    probs.append(m.predict_proba(X_test)[:,1])
    s, n = m.named_steps["scaler"], m.named_steps["mlp"]
    models.append({"mean":s.mean_.tolist(),"scale":s.scale_.tolist(),
                   "coefs":[c.tolist() for c in n.coefs_],
                   "intercepts":[b.tolist() for b in n.intercepts_]})

p=np.mean(np.vstack(probs),axis=0); yhat=(p>=.5).astype(int)
tn,fp,fn,tp=confusion_matrix(y_test,yhat).ravel()
metrics={"accuracy":accuracy_score(y_test,yhat),"sensitivity":recall_score(y_test,yhat),
         "specificity":tn/(tn+fp),"precision":precision_score(y_test,yhat),
         "f1":f1_score(y_test,yhat),"roc_auc":roc_auc_score(y_test,p)}

ranges={f:{"min":float(X[f].min()),"max":float(X[f].max()),
          "mean":float(X_train[f].mean()),"q05":float(X[f].quantile(.05)),
          "q95":float(X[f].quantile(.95))} for f in FEATURES}
payload={"platform":"NabzYar","version":"1.0","target":"arrhythmia","features":FEATURES,
         "threshold":.5,"ensemble_size":10,"models":models,"ranges":ranges,"metrics":metrics}
os.makedirs("model",exist_ok=True)
json.dump(payload,open(OUT,"w",encoding="utf-8"),ensure_ascii=False,indent=2)
print(json.dumps(metrics,indent=2))
