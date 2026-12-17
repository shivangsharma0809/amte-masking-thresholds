import pandas as pd, amte, sys
df=pd.read_csv("data/heart.csv"); print(df.shape, df.columns.tolist())
df=df.drop_duplicates().reset_index(drop=True); print("unique rows",len(df), df.target.value_counts().to_dict())
y=df.target
qn=["age","trestbps","chol"]; qc=["sex"]
non=[c for c in df.columns if c not in qn+qc+["target"]]
D=amte.Data(df,y,qn,qc,non)
left=amte.run_sweep("heart",D,"results/heart_sweep.csv",budget_s=int(sys.argv[1]),seeds=(0,1,2,3,4),n_estimators=100)
print("TASKS LEFT:",left)
