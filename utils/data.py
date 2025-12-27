import cv2
import matplotlib.pyplot as plt
import numpy as np

sample = images[0]
img = cv2.imread(os.path.join(IMG_DIR, sample))
h, w = img.shape[:2]

mask = np.zeros((h, w), dtype=np.uint8)

with open(os.path.join(LBL_DIR, sample.replace(".jpg", ".txt"))) as f:
    line = f.readline().split()

cls = int(line[0])
coords = list(map(float, line[1:]))

pts = []
for i in range(0, len(coords), 2):
    pts.append([int(coords[i]*w), int(coords[i+1]*h)])

cv2.fillPoly(mask, [np.array(pts)], cls+1)

plt.figure(figsize=(6,6))
plt.imshow(img[...,::-1])
plt.imshow(mask, alpha=0.4)
plt.title("Imagem + Máscara")
plt.axis("off")
plt.show()