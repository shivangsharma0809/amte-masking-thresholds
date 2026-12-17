import pandas as pd, sys, amte
cols=["age","workclass","fnlwgt","education","education-num","marital-status","occupation","relationship","race","sex","capital-gain","capital-loss","hours-per-week","native-country","income"]
df=pd.read_csv("data/adult-all.csv",header=None,names=cols,skipinitialspace=True)
y=(df.income==">50K").astype(int)
qn=["age","hours-per-week","capital-gain"]
qc=["sex","race","education","occupation","native-country","marital-status","relationship","workclass"]
non=["fnlwgt","capital-loss"]
D=amte.Data(df,y,qn,qc,non)
five="--five-seeds" in sys.argv
args=[a for a in sys.argv[1:] if a.isdigit()]
budget=int(args[0]) if args else 250
out="results/adult_r2_sweep_5seeds.csv" if five else "results/adult_r2_sweep.csv"
left=amte.run_sweep("adult_r2",D,out,budget_s=budget,seeds=(0,1,2,3,4) if five else (0,))
print("TASKS LEFT:",left)
