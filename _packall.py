import json, os, shutil
root = r"D:\Desktop\pstak\tmp\pool\python\exercises\practice"
os.makedirs(root, exist_ok=True)
src = os.path.join(os.getcwd(), "exercises", "practice")
d = json.load(open("config.json"))
pick = [e["slug"] for e in d["exercises"]["practice"]]
n = 0
for slug in pick:
    s = os.path.join(src, slug)
    if not os.path.isdir(s):
        continue
    t = os.path.join(root, slug)
    if os.path.isdir(t):
        shutil.rmtree(t)
    shutil.copytree(s, t)
    n += 1
print("packed", n, "python exercises")
