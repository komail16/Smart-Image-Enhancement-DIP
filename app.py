import os
import time
import tkinter as tk
from tkinter import ttk, filedialog
import cv2
import numpy as np
from PIL import Image, ImageTk
import dip_project as dip


class DIPDemoApp:
    def __init__(self, root):
        self.root = root
        self.root.title("CEN-444 DIP Lab — Interactive Smart Image Enhancement Demo")
        self.root.geometry("1220x720")
        self.root.configure(bg="#1e242b")

        self.clean_img = None
        self.current_path = "img1.jpeg"

        # Top Header
        header = tk.Frame(root, bg="#1b365d", pady=10)
        header.pack(fill=tk.X)
        tk.Label(
            header,
            text="Smart Image Enhancement & Noise Reduction System (CEN-444)",
            font=("Segoe UI", 14, "bold"),
            fg="white",
            bg="#1b365d",
        ).pack()
        tk.Label(
            header,
            text="Komail Nazir (01-134232-219)  |  Sharjeel Tahir (01-134232-235)  |  Bahria University Islamabad (H-11)",
            font=("Segoe UI", 9),
            fg="#d0e1f9",
            bg="#1b365d",
        ).pack()

        # Main Container
        main_frame = tk.Frame(root, bg="#1e242b")
        main_frame.pack(fill=tk.BOTH, expand=True, padx=12, pady=10)

        # Left Control Panel
        ctrl = tk.Frame(main_frame, bg="#28313b", width=290, padx=14, pady=14)
        ctrl.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 12))
        ctrl.pack_propagate(False)

        tk.Label(
            ctrl,
            text="LIVE DEMO CONTROLS",
            font=("Segoe UI", 11, "bold"),
            fg="#5bc0de",
            bg="#28313b",
        ).pack(anchor="w", pady=(0, 10))

        # 1. Dataset Selector
        tk.Label(
            ctrl,
            text="1. Select Test Image:",
            fg="white",
            bg="#28313b",
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w")
        self.img_var = tk.StringVar(value="img1.jpeg")
        img_combo = ttk.Combobox(
            ctrl,
            textvariable=self.img_var,
            state="readonly",
            values=["img1.jpeg", "img2.jpeg", "img3.jpeg", "img4.jpeg"],
        )
        img_combo.pack(fill=tk.X, pady=(2, 6))
        img_combo.bind("<<ComboboxSelected>>", lambda e: self.load_preset())

        tk.Button(
            ctrl,
            text="Browse Custom Image...",
            command=self.browse_image,
            bg="#3b4856",
            fg="white",
            relief=tk.FLAT,
            pady=4,
        ).pack(fill=tk.X, pady=(0, 10))

        # Synthetic Noise Checkbox
        self.synth_var = tk.BooleanVar(value=False)
        tk.Checkbutton(
            ctrl,
            text="Add Synthetic Noise (Ground Truth Mode)",
            variable=self.synth_var,
            command=self.update_pipeline,
            bg="#28313b",
            fg="#f0ad4e",
            selectcolor="#1e242b",
            activebackground="#28313b",
        ).pack(anchor="w", pady=(0, 10))

        # 2. Filter Type
        tk.Label(
            ctrl,
            text="2. Noise Reduction Filter:",
            fg="white",
            bg="#28313b",
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w")
        self.filter_var = tk.StringVar(value="Bilateral Filter")
        f_combo = ttk.Combobox(
            ctrl,
            textvariable=self.filter_var,
            state="readonly",
            values=["Bilateral Filter", "Median Filter", "Gaussian Filter", "None"],
        )
        f_combo.pack(fill=tk.X, pady=(2, 10))
        f_combo.bind("<<ComboboxSelected>>", lambda e: self.update_pipeline())

        # 3. Kernel Size Slider
        self.k_label = tk.Label(
            ctrl,
            text="3. Filter Kernel Size: 5x5",
            fg="white",
            bg="#28313b",
            font=("Segoe UI", 9, "bold"),
        )
        self.k_label.pack(anchor="w")
        self.kernel_var = tk.IntVar(value=5)
        tk.Scale(
            ctrl,
            from_=3,
            to=15,
            resolution=2,
            orient=tk.HORIZONTAL,
            variable=self.kernel_var,
            command=lambda v: self.update_pipeline(),
            bg="#28313b",
            fg="white",
            highlightthickness=0,
        ).pack(fill=tk.X, pady=(0, 10))

        # 4. Contrast Enhancement
        tk.Label(
            ctrl,
            text="4. Contrast Enhancement:",
            fg="white",
            bg="#28313b",
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w")
        self.enh_var = tk.StringVar(value="CLAHE")
        e_combo = ttk.Combobox(
            ctrl,
            textvariable=self.enh_var,
            state="readonly",
            values=["CLAHE", "Histogram Equalization", "None"],
        )
        e_combo.pack(fill=tk.X, pady=(2, 10))
        e_combo.bind("<<ComboboxSelected>>", lambda e: self.update_pipeline())

        # 5. CLAHE Clip Limit Slider
        self.clip_label = tk.Label(
            ctrl,
            text="5. CLAHE Clip Limit: 2.5",
            fg="white",
            bg="#28313b",
            font=("Segoe UI", 9, "bold"),
        )
        self.clip_label.pack(anchor="w")
        self.clip_var = tk.DoubleVar(value=2.5)
        tk.Scale(
            ctrl,
            from_=1.0,
            to=10.0,
            resolution=0.5,
            orient=tk.HORIZONTAL,
            variable=self.clip_var,
            command=lambda v: self.update_pipeline(),
            bg="#28313b",
            fg="white",
            highlightthickness=0,
        ).pack(fill=tk.X, pady=(0, 10))

        # 6. CLAHE Tile Grid Slider
        self.tile_label = tk.Label(
            ctrl,
            text="6. CLAHE Tile Grid: 8x8",
            fg="white",
            bg="#28313b",
            font=("Segoe UI", 9, "bold"),
        )
        self.tile_label.pack(anchor="w")
        self.tile_var = tk.IntVar(value=8)
        tk.Scale(
            ctrl,
            from_=2,
            to=16,
            resolution=2,
            orient=tk.HORIZONTAL,
            variable=self.tile_var,
            command=lambda v: self.update_pipeline(),
            bg="#28313b",
            fg="white",
            highlightthickness=0,
        ).pack(fill=tk.X, pady=(0, 10))

        # 7. Output View Mode
        tk.Label(
            ctrl,
            text="7. Display View Mode:",
            fg="white",
            bg="#28313b",
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w")
        self.view_var = tk.StringVar(value="Enhanced Color")
        v_combo = ttk.Combobox(
            ctrl,
            textvariable=self.view_var,
            state="readonly",
            values=[
                "Enhanced Color",
                "Otsu Segmentation Mask",
                "Morphological Open+Close",
                "Canny Edge Map",
            ],
        )
        v_combo.pack(fill=tk.X, pady=(2, 10))
        v_combo.bind("<<ComboboxSelected>>", lambda e: self.update_pipeline())

        # Right Visual & Metrics Area
        right_frame = tk.Frame(main_frame, bg="#1e242b")
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        # Two Image Panels Side-by-Side
        img_row = tk.Frame(right_frame, bg="#1e242b")
        img_row.pack(fill=tk.BOTH, expand=True)

        left_box = tk.Frame(img_row, bg="#14181d", bd=1, relief=tk.SOLID)
        left_box.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 6))
        self.in_title = tk.Label(
            left_box,
            text="Input Image",
            fg="#d0e1f9",
            bg="#14181d",
            font=("Segoe UI", 10, "bold"),
            pady=5,
        )
        self.in_title.pack()
        self.in_canvas = tk.Label(left_box, bg="#14181d")
        self.in_canvas.pack(fill=tk.BOTH, expand=True)

        right_box = tk.Frame(img_row, bg="#14181d", bd=1, relief=tk.SOLID)
        right_box.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(6, 0))
        self.out_title = tk.Label(
            right_box,
            text="Processed Output",
            fg="#5cb85c",
            bg="#14181d",
            font=("Segoe UI", 10, "bold"),
            pady=5,
        )
        self.out_title.pack()
        self.out_canvas = tk.Label(right_box, bg="#14181d")
        self.out_canvas.pack(fill=tk.BOTH, expand=True)

        # Bottom Live Metrics Bar
        metrics_box = tk.Frame(right_frame, bg="#28313b", pady=10, padx=12)
        metrics_box.pack(fill=tk.X, pady=(10, 0))
        self.metrics_lbl = tk.Label(
            metrics_box,
            text="Metrics loading...",
            font=("Consolas", 10, "bold"),
            fg="#ffffff",
            bg="#28313b",
        )
        self.metrics_lbl.pack()

        self.load_preset()

    def load_preset(self):
        fname = self.img_var.get()
        self.synth_var.set("img4" in fname)
        if os.path.exists(fname):
            self.current_path = fname
            self.clean_img = cv2.imread(fname)
            self.update_pipeline()

    def browse_image(self):
        path = filedialog.askopenfilename(
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp")]
        )
        if path:
            self.current_path = path
            self.clean_img = cv2.imread(path)
            self.update_pipeline()

    def to_tk_image(self, cv_img, max_w=430, max_h=470):
        if len(cv_img.shape) == 2:
            rgb = cv2.cvtColor(cv_img, cv2.COLOR_GRAY2RGB)
        else:
            rgb = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        scale = min(max_w / w, max_h / h)
        resized = cv2.resize(
            rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA
        )
        return ImageTk.PhotoImage(Image.fromarray(resized))

    def update_pipeline(self):
        if self.clean_img is None:
            return

        k = self.kernel_var.get()
        clip = self.clip_var.get()
        tile = self.tile_var.get()
        self.k_label.config(text=f"3. Filter Kernel Size: {k}x{k}")
        self.clip_label.config(text=f"5. CLAHE Clip Limit: {clip}")
        self.tile_label.config(text=f"6. CLAHE Tile Grid: {tile}x{tile}")

        degraded = (
            dip.create_degraded_image(self.clean_img, "mixed")
            if self.synth_var.get()
            else self.clean_img.copy()
        )
        noise_sigma = dip.estimate_noise_level(
            cv2.cvtColor(degraded, cv2.COLOR_BGR2GRAY)
        )

        t0 = time.perf_counter()
        proc = degraded.copy()

        f_choice = self.filter_var.get()
        if f_choice == "Median Filter":
            proc = cv2.medianBlur(proc, k)
        elif f_choice == "Gaussian Filter":
            proc = cv2.GaussianBlur(proc, (k, k), 1.2)
        elif f_choice == "Bilateral Filter":
            proc = cv2.bilateralFilter(proc, d=k, sigmaColor=50, sigmaSpace=50)

        e_choice = self.enh_var.get()
        if e_choice == "CLAHE":
            proc = dip.apply_clahe(proc, clip=clip, grid=(tile, tile))
        elif e_choice == "Histogram Equalization":
            proc = dip.apply_histogram_equalization(proc)

        ms = (time.perf_counter() - t0) * 1000.0

        metrics = dip.evaluate_metrics(self.clean_img, proc, ms)
        seg = dip.segment_and_morphology(proc)
        feats = dip.extract_image_features(
            proc, seg.get("morph_clean"), seg.get("canny")
        )

        v_choice = self.view_var.get()
        if v_choice == "Otsu Segmentation Mask":
            display_out = seg.get("otsu")
        elif v_choice == "Morphological Open+Close":
            display_out = seg.get("morph_clean")
        elif v_choice == "Canny Edge Map":
            display_out = seg.get("canny")
        else:
            display_out = proc

        self.in_title.config(text=f"Input Image (Est. Noise σ = {noise_sigma})")
        self.out_title.config(text=f"Output: {f_choice} + {e_choice} [{v_choice}]")

        self.tk_in = self.to_tk_image(degraded)
        self.tk_out = self.to_tk_image(display_out)
        self.in_canvas.config(image=self.tk_in)
        self.out_canvas.config(image=self.tk_out)

        self.metrics_lbl.config(
            text=(
                f"MSE: {metrics.get('MSE')}  |  PSNR: {metrics.get('PSNR (dB)')} dB  |  "
                f"SSIM: {metrics.get('SSIM')}  |  EPI: {metrics.get('EPI')}  |  "
                f"Entropy: {feats.get('Entropy (bits)')} bits  |  Contours: {feats.get('Valid Contours')}  |  "
                f"Time: {metrics.get('Time (ms)')} ms"
            )
        )


if __name__ == "__main__":
    root = tk.Tk()
    app = DIPDemoApp(root)
    root.mainloop()
