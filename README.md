# Contrast enhancement for medical images

A small preprocessing workflow for greyscale X-rays, built from the methods in my B.Tech Medical Imaging practicals (MIT-ADT, 2025).

In class each method was a separate notebook. Here they run as one pipeline on two openly licensed X-rays, with one extra question the practicals didn't ask: **what does each method do to noise?**

![Original, global equalisation and CLAHE on a hand X-ray, with histograms](results/hand-xray-dorsoplantar/3_enhance.png)

## The workflow

| Step | What it does | From |
|---|---|---|
| 1. Inspect | Intensity statistics and histogram | Practical 1 |
| 2. Denoise | Mean, Gaussian and median filters, 5 x 5 | Practical 3 |
| 3. Enhance | Global histogram equalisation and CLAHE (clip 2, 8 x 8 tiles) | Practical 2 |
| 4. Tune | CLAHE clip limit 1, 2, 5 and 10, and 2, 8 and 16 tiles | Added for this project |
| 5. Measure | Contrast, fine detail and noise for every output | Added for this project |

## Results

Noise is measured in the same pixels for every output: the flattest 20% of the original image, where there should be no real structure.

**Hand X-ray**

| Output | RMS contrast | Fine detail (Laplacian variance) | Noise in flat regions |
|---|---|---|---|
| Original | 0.205 | 127 | **0.44** |
| Global equalisation | 0.279 | 243 | **4.23** |
| CLAHE, clip 2 | 0.228 | 369 | **1.09** |
| CLAHE, clip 5 | 0.235 | 663 | **2.05** |
| Median 5 x 5, then CLAHE clip 2 | 0.227 | 61 | **0.16** |

**Chest X-ray**

| Output | RMS contrast | Fine detail (Laplacian variance) | Noise in flat regions |
|---|---|---|---|
| Original | 0.187 | 17 | **0.87** |
| Global equalisation | 0.288 | 48 | **1.44** |
| CLAHE, clip 2 | 0.217 | 74 | **1.99** |
| CLAHE, clip 5 | 0.227 | 185 | **3.47** |
| Median 5 x 5, then CLAHE clip 2 | 0.217 | 28 | **0.60** |

## Findings

1. **Global equalisation gives the biggest overall contrast but can wash out the region you care about.** On the hand X-ray it pushes the wrist bones towards white and turns the dark background into visible grain (noise up about ten times).
2. **CLAHE brings out local structure.** The trabecular texture inside the wrist bones becomes visible at clip 2.
3. **The clip limit is a trade-off, not a quality dial.** Going from clip 2 to clip 5 roughly doubles both fine detail and noise on both images.
4. **Denoising first is not free.** A median filter before CLAHE gives the lowest noise, but it also removes most of the fine texture. The filter cannot tell noise from small real structure.

![Zoomed crop of the wrist from each output](results/hand-xray-dorsoplantar/5_zoom.png)

## Limits

- These measures describe images. They do not show that any output is better for diagnosis. That would need readers, a clinical task and ground truth.
- Two images only, both 8-bit and resized to at most 1024 pixels. Clinical X-rays are usually 12 to 16 bit.
- The noise measure is a simple residual against a 3 x 3 median filter in flat regions. It is a proxy, not a calibrated noise estimate.

## Running it

```bash
pip install -r requirements.txt
python workflow.py images/hand-xray-dorsoplantar.png --out results/hand-xray-dorsoplantar
python workflow.py images/chest-xray-pa.png --out results/chest-xray-pa
python workflow.py your-image.png --clip 3 --tiles 8
```

Each run writes the five step figures, the processed images, `5_metrics.csv` and `summary.json` to the output folder.

## Image credits

Both images are public domain under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). They are resized greyscale copies.

- `images/hand-xray-dorsoplantar.png`: [X-ray of normal hand by dorsoplantar projection](https://commons.wikimedia.org/wiki/File:X-ray_of_normal_hand_by_dorsoplantar_projection.jpg) by Mikael Häggström, M.D. (an X-ray of his own hand), Wikimedia Commons.
- `images/chest-xray-pa.png`: [Chest Xray PA 3-8-2010](https://commons.wikimedia.org/wiki/File:Chest_Xray_PA_3-8-2010.png) by Stillwaterising, Wikimedia Commons.

The images I used in class are not included.

Tools: Python, OpenCV, NumPy, Matplotlib.

The code is under the MIT licence (see `LICENSE`). The two images are public domain (CC0), as credited above.
