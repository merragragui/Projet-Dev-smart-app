import shutil
from pathlib import Path
import pandas as pd, yaml
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/annotations.csv")
classes = sorted(df.classe.unique())
cid = {c: i for i, c in enumerate(classes)}
print("Classes :", cid)

# Une ligne par image, stratifiée sur la classe de la première boîte
imgs = df.drop_duplicates("image")[["image", "path", "classe"]]
train, tmp = train_test_split(imgs, test_size=0.30, stratify=imgs.classe, random_state=42)
val, test = train_test_split(tmp, test_size=0.50, stratify=tmp.classe, random_state=42)

OUT = Path("data/yolo")
if OUT.exists():
    shutil.rmtree(OUT)

for name, part in [("train", train), ("val", val), ("test", test)]:
    (OUT / "images" / name).mkdir(parents=True)
    (OUT / "labels" / name).mkdir(parents=True)
    for _, r in part.iterrows():
        src = Path(r.path)
        shutil.copy(src, OUT / "images" / name / f"{r.image}{src.suffix}")
        lines = []
        for _, b in df[df.image == r.image].iterrows():
            xc = (b.x1 + b.x2) / 2 / b.W
            yc = (b.y1 + b.y2) / 2 / b.H
            w = (b.x2 - b.x1) / b.W
            h = (b.y2 - b.y1) / b.H
            lines.append(f"{cid[b.classe]} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
        (OUT / "labels" / name / f"{r.image}.txt").write_text("\n".join(lines))
    part.to_csv(f"data/split_{name}.csv", index=False)
    print(name, len(part), "images")

yaml.safe_dump({"path": str(OUT.resolve()), "train": "images/train", "val": "images/val",
                "test": "images/test", "names": {i: c for c, i in cid.items()}},
               open("data/yolo/data.yaml", "w"), sort_keys=False)