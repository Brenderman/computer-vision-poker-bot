import os
import re
import shutil
import random


IMAGE_SRC   = r"C:\Users\brend\OneDrive\Documents\poker_project\archive\Images\Images"
OUT_ROOT    = r"C:\Users\brend\OneDrive\Documents\poker_project\datasets\poker_data"
TRAIN_SPLIT = 0.80
SEED        = 42
VALID_RANKS = {"A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"}
VALID_SUITS = {"C", "D", "H", "S"}


def parse(filename: str):
    name = os.path.splitext(filename)[0]  

    if name.lower().startswith("joker"):
        return "joker"

    m = re.fullmatch(r'(10|[AaKkQqJj2-9])([CDHScdhs])(\d+)', name)
    if m:
        rank = m.group(1).upper()
        suit = m.group(2).lower()
        return rank + suit

    return None

def main():
    random.seed(SEED)

    images = [f for f in os.listdir(IMAGE_SRC)
              if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

    labelfiles = {}
    skipped = 0
    for img in images:
        lbl = parse(img)
        if lbl is None:
            skipped += 1
            continue
        labelfiles.setdefault(lbl, []).append(img)

    print(f"Found {len(labelfiles)} classes, {len(images)-skipped} images "
          f"({skipped} skipped).")

    for lbl, files in labelfiles.items():
        random.shuffle(files)
        split = int(len(files) * TRAIN_SPLIT)
        splits = {"train": files[:split], "val": files[split:]}

        for splitname, flist in splits.items():
            dest = os.path.join(OUT_ROOT, splitname, lbl)
            os.makedirs(dest, exist_ok=True)
            for fname in flist:
                shutil.copy(
                    os.path.join(IMAGE_SRC, fname),
                    os.path.join(dest, fname),
                )

    print("Dataset prepared.")


if __name__ == "__main__":
    main()