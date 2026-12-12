from julvec.model import build_model
import numpy as np, time
t=time.time(); m=build_model(cache=True)
print("ok", m.M.shape, f"{time.time()-t:.0f}s")
print("PCA var:", m.pca_var)
for t_,n in enumerate(m.topic_names):
    members=m.df[m.topic_of==t_]
    print(t_, n, "| n=",len(members), "|", ", ".join(members.name.head(6)))
