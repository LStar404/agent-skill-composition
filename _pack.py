import json, os, shutil, sys
root = r"D:\Desktop\pstak\tmp\easy-pack\python\exercises\practice"
os.makedirs(root, exist_ok=True)
src = os.path.join(os.getcwd(), "exercises", "practice")
d = json.load(open("config.json"))
pick = [e["slug"] for e in d["exercises"]["practice"] if e.get("difficulty") in (1, 2)]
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
print("copied", n, "to", root)
