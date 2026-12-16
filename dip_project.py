import os
import time
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import ndimage

# ==========================================
# 1. TUNABLE PARAMETERS (For Live Demo & Section 8)
# ==========================================
GAUSSIAN_KERNEL = (5, 5)
GAUSSIAN_SIGMA = 1.2
MEDIAN_KERNEL = 5
CLAHE_CLIP_LIMIT = 2.5
CLAHE_TILE_GRID = (8, 8)
MORPH_KERNEL_SIZE = (3, 3)

OUTPUT_DIR = "results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==========================================
# 2. SYNTHETIC DEGRADATION & NOISE ESTIMATION
# ==========================================
def create_degraded_image(clean_img, noise_type="mixed"):
    low_contrast = cv2.convertScaleAbs(clean_img, alpha=0.55, beta=-20)
    if noise_type == "gaussian":
        gauss = np.random.normal(0, 18, low_contrast.shape).astype(np.float32)
        noisy = np.clip(low_contrast.astype(np.float32) + gauss, 0, 255).astype(np.uint8)
    elif noise_type == "salt_pepper":
        noisy = low_contrast.copy()
        prob = 0.02
        rnd = np.random.rand(*noisy.shape[:2])
        noisy[rnd < prob / 2] = 0
        noisy[rnd > 1 - prob / 2] = 255
    else:
        gauss = np.random.normal(0, 12, low_contrast.shape).astype(np.float32)
        noisy = np.clip(low_contrast.astype(np.float32) + gauss, 0, 255).astype(np.uint8)
        prob = 0.015
        rnd = np.random.rand(*noisy.shape[:2])
        noisy[rnd < prob / 2] = 0
        noisy[rnd > 1 - prob / 2] = 255
    return noisy

def estimate_noise_level(gray_img):
    H, W = gray_img.shape
    M = [[1, -2, 1], [-2, 4, -2], [1, -2, 1]]
    sigma = np.sum(np.sum(np.absolute(ndimage.convolve(gray_img.astype(float), M))))
    sigma = sigma * np.sqrt(0.5 * np.pi) / (6 * (W - 2) * (H - 2))
    return round(sigma, 2)

# ==========================================
# 3. SECTION 4: PRE-PROCESSING & ENHANCEMENT
# ==========================================
def apply_gaussian_filter(img, ksize=GAUSSIAN_KERNEL, sigma=GAUSSIAN_SIGMA):
    return cv2.GaussianBlur(img, ksize, sigma)

def apply_median_filter(img, ksize=MEDIAN_KERNEL):
    return cv2.medianBlur(img, ksize)

def apply_bilateral_filter(img):
    return cv2.bilateralFilter(img, d=5, sigmaColor=50, sigmaSpace=50)

def apply_histogram_equalization(img):
    if len(img.shape) == 2:
        return cv2.equalizeHist(img)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    return cv2.cvtColor(cv2.merge((cv2.equalizeHist(l), a, b)), cv2.COLOR_LAB2BGR)

def apply_clahe(img, clip=CLAHE_CLIP_LIMIT, grid=CLAHE_TILE_GRID):
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=grid)
    if len(img.shape) == 2:
        return clahe.apply(img)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    return cv2.cvtColor(cv2.merge((clahe.apply(l), a, b)), cv2.COLOR_LAB2BGR)

# ==========================================
# 4. SECTION 5: SEGMENTATION & MORPHOLOGY
# ==========================================
def segment_and_morphology(enhanced_img):
    gray = cv2.cvtColor(enhanced_img, cv2.COLOR_BGR2GRAY)
    _, otsu_mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    adaptive_mask = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                          cv2.THRESH_BINARY, 15, 4)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, MORPH_KERNEL_SIZE)
    morph_open = cv2.morphologyEx(otsu_mask, cv2.MORPH_OPEN, kernel)
    morph_clean = cv2.morphologyEx(morph_open, cv2.MORPH_CLOSE, kernel)

    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    sobel_mag = np.uint8(np.clip(np.sqrt(sobelx**2 + sobely**2), 0, 255))
    canny_edges = cv2.Canny(gray, 100, 200)

    return {
        "otsu": otsu_mask,
        "adaptive": adaptive_mask,
        "morph_clean": morph_clean,
        "sobel": sobel_mag,
        "canny": canny_edges
    }

# ==========================================
# 5. SECTION 6 & 7: FEATURE EXTRACTION & METRICS
# ==========================================
def extract_image_features(img, morph_mask, canny_edges):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hist = cv2.calcHist([gray], (0,), None, (256,), (0, 256)).ravel()
    prob = hist / (hist.sum() + 1e-7)
    entropy = -np.sum(prob[prob > 0] * np.log2(prob[prob > 0]))
    contours, _ = cv2.findContours(morph_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid_contours = [c for c in contours if cv2.contourArea(c) > 25]
    edge_density = (np.count_nonzero(canny_edges) / canny_edges.size) * 100.0
    return {
        "Mean Intensity": round(float(np.mean(gray)), 2),
        "Contrast (Std)": round(float(np.std(gray)), 2),
        "Entropy (bits)": round(float(entropy), 3),
        "Edge Density (%)": round(float(edge_density), 2),
        "Valid Contours": len(valid_contours)
    }

def compute_mse(img1, img2):
    return float(np.mean((img1.astype(np.float64) - img2.astype(np.float64)) ** 2))

def compute_psnr(img1, img2):
    m = compute_mse(img1, img2)
    return 100.0 if m == 0 else 10.0 * np.log10((255.0 ** 2) / m)

def compute_ssim(img1, img2):
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    img1, img2 = img1.astype(np.float64), img2.astype(np.float64)
    k = cv2.getGaussianKernel(11, 1.5)
    w = np.outer(k, k.transpose())
    mu1, mu2 = cv2.filter2D(img1, -1, w)[5:-5, 5:-5], cv2.filter2D(img2, -1, w)[5:-5, 5:-5]
    mu1_sq, mu2_sq, mu1_mu2 = mu1**2, mu2**2, mu1 * mu2
    s1_sq = cv2.filter2D(img1**2, -1, w)[5:-5, 5:-5] - mu1_sq
    s2_sq = cv2.filter2D(img2**2, -1, w)[5:-5, 5:-5] - mu2_sq
    s12 = cv2.filter2D(img1 * img2, -1, w)[5:-5, 5:-5] - mu1_mu2
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * s12 + C2)) / ((mu1_sq + mu2_sq + C1) * (s1_sq + s2_sq + C2))
    return float(ssim_map.mean())

def compute_epi(ref_img, proc_img):
    rg = cv2.cvtColor(ref_img, cv2.COLOR_BGR2GRAY)
    pg = cv2.cvtColor(proc_img, cv2.COLOR_BGR2GRAY)
    e1, e2 = cv2.Canny(rg, 100, 200) > 0, cv2.Canny(pg, 100, 200) > 0
    tot = e1.sum() + e2.sum()
    return 1.0 if tot == 0 else round((2.0 * np.logical_and(e1, e2).sum()) / tot, 4)

def evaluate_metrics(reference, target, exec_time_ms):
    rg = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    tg = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY)
    return {
        "MSE": round(compute_mse(rg, tg), 2),
        "PSNR (dB)": round(compute_psnr(rg, tg), 2),
        "SSIM": round(compute_ssim(rg, tg), 4),
        "EPI": compute_epi(reference, target),
        "Time (ms)": round(exec_time_ms, 2)
    }

# ==========================================
# 6. MAIN EXECUTION & VISUALIZATION
# ==========================================
def run_full_pipeline(image_path, save_folder, use_synthetic_degradation=False):
    clean_img = cv2.imread(image_path)
    if clean_img is None:
        print(f"[ERROR] Failed to read {image_path}")
        return

    degraded_img = create_degraded_image(clean_img, "mixed") if use_synthetic_degradation else clean_img.copy()
    noise_score = estimate_noise_level(cv2.cvtColor(degraded_img, cv2.COLOR_BGR2GRAY))
    print(f"[DIAGNOSTIC] Estimated Input Noise (Sigma): {noise_score}")

    pipelines = {
        "1. Input": lambda x: x,
        "2. Gaussian+HistEq": lambda x: apply_histogram_equalization(apply_gaussian_filter(x)),
        "3. Gaussian+CLAHE": lambda x: apply_clahe(apply_gaussian_filter(x)),
        "4. Bilateral+CLAHE": lambda x: apply_clahe(apply_bilateral_filter(x)),
        "5. Median+CLAHE (Proposed)": lambda x: apply_clahe(apply_median_filter(x)),
    }

    results_images, metrics_list, feature_list = {}, [], []

    for name, func in pipelines.items():
        t0 = time.perf_counter()
        proc = func(degraded_img)
        ms = (time.perf_counter() - t0) * 1000.0
        results_images[name] = proc

        m = evaluate_metrics(clean_img, proc, ms)
        m["Pipeline"] = name
        metrics_list.append(m)

        seg = segment_and_morphology(proc)
        feat = extract_image_features(proc, seg["morph_clean"], seg["canny"])
        feat["Pipeline"] = name
        feature_list.append(feat)

    df_metrics = pd.DataFrame(metrics_list)[["Pipeline", "MSE", "PSNR (dB)", "SSIM", "EPI", "Time (ms)"]]
    df_feats = pd.DataFrame(feature_list)[["Pipeline", "Mean Intensity", "Contrast (Std)", "Entropy (bits)", "Edge Density (%)", "Valid Contours"]]

    print("\n--- QUANTITATIVE METRICS ---")
    print(df_metrics.to_string(index=False))
    print("\n--- EXTRACTED FEATURES ---")
    print(df_feats.to_string(index=False))

    df_metrics.to_csv(os.path.join(save_folder, "evaluation_metrics.csv"), index=False)
    df_feats.to_csv(os.path.join(save_folder, "extracted_features.csv"), index=False)

    # Save 1: Enhancement Comparison Grid
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    flat_ax1 = axes.ravel()
    flat_ax1.item(0).imshow(cv2.cvtColor(clean_img, cv2.COLOR_BGR2RGB))
    flat_ax1.item(0).set_title("0. Reference / Original")
    flat_ax1.item(0).axis("off")

    for idx, (name, img_res) in enumerate(results_images.items(), start=1):
        ax = flat_ax1.item(idx)
        ax.imshow(cv2.cvtColor(img_res, cv2.COLOR_BGR2RGB))
        r = df_metrics[df_metrics["Pipeline"] == name].iloc[0]
        ax.set_title(f"{name}\nPSNR: {r['PSNR (dB)']}dB | SSIM: {r['SSIM']} | EPI: {r['EPI']}")
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(save_folder, "stage1_enhancement_comparison.png"), dpi=250)
    plt.close()

       # Save 2: Segmentation, Morphology & Histogram Progression
    best_img = results_images.get("5. Median+CLAHE (Proposed)")
    seg_best = segment_and_morphology(best_img)
    fig2, ax2 = plt.subplots(2, 3, figsize=(15, 8))
    flat_ax2 = ax2.ravel()

    panels = (
        (cv2.cvtColor(best_img, cv2.COLOR_BGR2RGB), "Enhanced (Median+CLAHE)", None),
        (seg_best.get("otsu"), "Otsu Thresholding", "gray"),
        (seg_best.get("morph_clean"), "Morphological Open+Close", "gray"),
        (seg_best.get("sobel"), "Sobel Gradient Magnitude", "gray"),
        (seg_best.get("canny"), "Canny Edge Map", "gray"),
    )

    for idx, (im, title, cmap) in enumerate(panels):
        ax = flat_ax2.item(idx)
        ax.imshow(im, cmap=cmap)
        ax.set_title(title)
        ax.axis("off")

    hist_ax = flat_ax2.item(5)
    hist_ax.hist(cv2.cvtColor(degraded_img, cv2.COLOR_BGR2GRAY).ravel(), 256, (0, 256), color="red", alpha=0.5, label="Input")
    hist_ax.hist(cv2.cvtColor(best_img, cv2.COLOR_BGR2GRAY).ravel(), 256, (0, 256), color="green", alpha=0.6, label="Enhanced")
    hist_ax.set_title("Intensity Histogram Shift")
    hist_ax.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(save_folder, "stage2_segmentation_features.png"), dpi=250)
    plt.close()
    print(f"[SAVED] Results saved in '{save_folder}/'\n")


if __name__ == "__main__":
    image_files = (
        ("img1_cctv", "img1.jpeg", False),
        ("img2_noisy", "img2.jpeg", False),
        ("img3_plate", "img3.jpeg", False),
        ("img4_clean", "img4.jpeg", True),
    )
    for tag, path, synth in image_files:
        if os.path.exists(path):
            print(f"================ PROCESSING {tag.upper()} ================")
            sub_dir = os.path.join(OUTPUT_DIR, tag)
            os.makedirs(sub_dir, exist_ok=True)
            run_full_pipeline(path, sub_dir, synth)
        else:
            print(f"[WARNING] Could not find '{path}' in current folder!")
