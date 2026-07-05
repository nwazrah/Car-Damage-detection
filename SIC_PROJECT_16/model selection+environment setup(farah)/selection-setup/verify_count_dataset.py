import os
from collections import Counter

# Dataset root folder
dataset_root = r"C:\Users\DELL\Documents\car-Damage-detection\dataset"
IMG_EXTS = ('.jpg', '.jpeg', '.png')


splits = ['train', 'val', 'test']
counter = Counter()

for split in splits:
    img_folder = os.path.join(dataset_root, 'images', split)
    lbl_folder = os.path.join(dataset_root, 'labels', split)

    # تحقق من وجود المجلدات
    if not os.path.exists(img_folder):
        print(f"ERROR: Image folder not found: {img_folder}")
        continue
    if not os.path.exists(lbl_folder):
        print(f"ERROR: Label folder not found: {lbl_folder}")
        continue

    # قراءة الصور والlabels بدون امتداد
    images = [os.path.splitext(f)[0] for f in os.listdir(img_folder) if f.endswith(IMG_EXTS)]
    labels = [os.path.splitext(f)[0] for f in os.listdir(lbl_folder) if f.endswith('.txt')]


    # عد كل class
    for lbl_name in labels:
        lbl_path = os.path.join(lbl_folder, lbl_name + '.txt')
        try:
            with open(lbl_path, 'r') as f:
                for line in f:
                    if line.strip():
                        cls = int(line.split()[0])
                        counter[cls] += 1
        except Exception as e:
            print(f"Error reading {lbl_path}: {e}")

# طباعة class counts
print("\n=== Class Counts ===")
for cls, count in sorted(counter.items()):
    print(f"Class {cls}: {count}")
