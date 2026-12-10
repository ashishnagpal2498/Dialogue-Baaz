# import pandas as pd
# d = pd.read_csv("data/interim/dialogues_dropped.csv")
# print(d["drop_reason"].value_counts())
# for reason in d["drop_reason"].unique():
#     print("\n==", reason)
#     print(d[d["drop_reason"] == reason].sample(min(15, (d["drop_reason"] == reason).sum()), random_state=1)[["movie", "dialogue"]].to_string())


#  Available Groq Models 
import os
from dotenv import load_dotenv
from groq import Groq
load_dotenv()
for m in Groq(api_key=os.environ["GROQ_API_KEY"]).models.list().data:
    print(m.id)