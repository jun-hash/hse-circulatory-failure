"""QA contact sheets: slides/render/{lang}-NN.jpg → sheet_{lang}K.jpg (6 per sheet)."""
import glob, os
from PIL import Image
os.chdir(os.path.join(os.path.dirname(__file__), "render"))
for L in ["ko", "en"]:
    fs = sorted(glob.glob(f"{L}-*.jpg"))
    for k in range(0, len(fs), 6):
        ims = [Image.open(f) for f in fs[k:k + 6]]
        w, h = ims[0].size
        sh = Image.new("RGB", (w * 2 + 10, h * 3 + 20), "gray")
        for i, im in enumerate(ims):
            sh.paste(im, ((i % 2) * (w + 10), (i // 2) * (h + 10)))
        sh.save(f"sheet_{L}{k // 6}.jpg", quality=85)
