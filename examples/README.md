# Examples

Bring your own equirectangular `.png` / `.jpg`. The image must have a 2:1
aspect ratio (e.g. 2048×1024, 4096×2048).

A quick sanity test:

```bash
ringsplat --input your-pano.png --output out.ply \
          --side-count 4 --face-size 512 --device mps
```

If your image is not exactly 2:1, pad it horizontally first:

```python
from PIL import Image
img = Image.open("pano.png").convert("RGB")
w, h = img.size
target_w = h * 2
new = Image.new("RGB", (target_w, h), (0, 0, 0))
new.paste(img, ((target_w - w) // 2, 0))
new.save("pano_2to1.png")
```
