import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
import cv2
import numpy as np
import os
import matplotlib.pyplot as plt

# Variant 4

# Helper conversions
def cv2_to_pil(cv_img):
    if cv_img is None:
        return None
    if len(cv_img.shape) == 2:
        return Image.fromarray(cv_img)
    else:
        rgb = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb)

def pil_to_cv2(pil_img):
    arr = np.array(pil_img)
    if arr.ndim == 2:
        return arr
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

def ensure_gray(img):
    if img is None:
        return None
    if len(img.shape) == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


# Image processing ops

def linear_contrast(img, alpha=1.0, beta=0):
    res = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)
    return res

def histogram_equalize(img, mode='global'):
    if img is None:
        return None
    if len(img.shape) == 3:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        v = hsv[:, :, 2]
        if mode == 'global':
            v2 = cv2.equalizeHist(v)
        else:
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            v2 = clahe.apply(v)
        hsv[:, :, 2] = v2
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    else:
        if mode == 'global':
            return cv2.equalizeHist(img)
        else:
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            return clahe.apply(img)

def show_histogram(img, separate_rgb=False):
    if img is None:
        return
    plt.figure(figsize=(6,3))
    if len(img.shape) == 3 and separate_rgb:
        colors = ('r','g','b')
        for i,col in enumerate(colors):
            hist = cv2.calcHist([img],[i],None,[256],[0,256])
            plt.plot(hist, color=col)
        plt.title('RGB histogram')
    else:
        gray = ensure_gray(img)
        hist = cv2.calcHist([gray],[0],None,[256],[0,256])
        plt.plot(hist, color='k')
        plt.title('Grayscale histogram')
    plt.xlim([0,256])
    plt.tight_layout()
    plt.show()

def detect_keypoints(img, method='ORB', max_kp=500):
    gray = ensure_gray(img)
    if method == 'ORB':
        orb = cv2.ORB_create(nfeatures=max_kp)
        kps = orb.detect(gray, None)
        kps, des = orb.compute(gray, kps)
    elif method == 'FAST':
        fast = cv2.FastFeatureDetector_create()
        kps = fast.detect(gray, None)
    else:
        orb = cv2.ORB_create(nfeatures=max_kp)
        kps = orb.detect(gray, None)
        kps, des = orb.compute(gray, kps)
    out = cv2.drawKeypoints(img, kps, None, color=(0,255,0), flags=0)
    return out, kps

def detect_lines(img, rho=1, theta=np.pi/180, threshold=100, minLineLength=50, maxLineGap=10):
    gray = ensure_gray(img)
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(edges, rho, theta, threshold, minLineLength=minLineLength, maxLineGap=maxLineGap)
    out = img.copy() if len(img.shape)==3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if lines is not None:
        for x1,y1,x2,y2 in lines[:,0]:
            cv2.line(out, (x1,y1), (x2,y2), (0,0,255), 2)
    return out, edges, lines

def detect_brightness_jumps(img, method='Sobel', thresh=50):
    gray = ensure_gray(img)
    if method == 'Sobel':
        gx = cv2.Sobel(np.float32(gray), cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(np.float32(gray), cv2.CV_64F, 0, 1, ksize=3)
        mag = np.sqrt(gx*gx + gy*gy)
        mag = np.uint8(np.clip(mag/np.max(mag)*255, 0, 255)) if np.max(mag)!=0 else np.uint8(mag)
        _, mask = cv2.threshold(mag, thresh, 255, cv2.THRESH_BINARY)
        colored = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        colored[mask>0] = [0,0,255]
        return colored, mag, mask
    elif method == 'Laplacian':
        lap = cv2.Laplacian(gray, cv2.CV_64F)
        lap_abs = np.uint8(np.absolute(lap))
        _, mask = cv2.threshold(lap_abs, thresh, 255, cv2.THRESH_BINARY)
        colored = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        colored[mask>0] = [0,255,0]
        return colored, lap_abs, mask
    else:
        edges = cv2.Canny(gray, 50, 150)
        colored = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        colored[edges>0] = [255,0,0]
        return colored, edges, edges

def segmentation_threshold(img, method='global', blockSize=11, C=2):
    gray = ensure_gray(img)
    if method == 'global':
        blur = cv2.GaussianBlur(gray, (5,5), 0)
        _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return th
    elif method == 'adaptive_mean':
        return cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, blockSize, C)
    else:
        return cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, blockSize, C)

def segmentation_watershed(img):
    orig = img.copy()
    gray = cv2.cvtColor(orig, cv2.COLOR_BGR2GRAY) if len(orig.shape)==3 else orig
    ret, thresh = cv2.threshold(gray,0,255,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)
    kernel = np.ones((3,3),np.uint8)
    opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
    sure_bg = cv2.dilate(opening, kernel, iterations=3)
    dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2,5)
    ret, sure_fg = cv2.threshold(dist_transform, 0.5*dist_transform.max(), 255, 0)
    sure_fg = np.uint8(sure_fg)
    unknown = cv2.subtract(sure_bg, sure_fg)
    ret, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown==255] = 0
    markers = cv2.watershed(cv2.cvtColor(orig, cv2.COLOR_BGR2RGB), markers)
    out = orig.copy()
    out[markers == -1] = [0,0,255]
    label_hue = np.uint8(179*markers/np.max(markers))
    blank_ch = 255*np.ones_like(label_hue)
    labeled_img = cv2.merge([label_hue, blank_ch, blank_ch])
    labeled_img = cv2.cvtColor(labeled_img, cv2.COLOR_HSV2BGR)
    labeled_img[label_hue==0] = 0
    return labeled_img

# GUI
class App:
    def __init__(self, root):
        self.root = root
        root.title("ImageLab — Variant 4 (Segmentation / Points / Lines / Brightness Jumps)")
        self.frame = ttk.Frame(root, padding=8)
        self.frame.pack(fill=tk.BOTH, expand=True)

        # images
        self.cv_img = None
        self.orig_img = None
        self.result_img = None

        # UI layout: left controls, right canvas
        left = ttk.Frame(self.frame)
        left.grid(row=0, column=0, sticky="ns")
        right = ttk.Frame(self.frame)
        right.grid(row=0, column=1, sticky="nsew")
        self.frame.columnconfigure(1, weight=1)
        self.frame.rowconfigure(0, weight=1)

        # Controls
        ttk.Button(left, text="Load image...", command=self.load_image).pack(fill=tk.X, pady=2)
        ttk.Button(left, text="Save result...", command=self.save_result).pack(fill=tk.X, pady=2)
        ttk.Separator(left).pack(fill=tk.X, pady=6)

        # Histogram & equalize
        ttk.Label(left, text="Histogram / Equalize:").pack(anchor="w")
        ttk.Button(left, text="Show histogram (gray)", command=lambda: show_histogram(self.cv_img, separate_rgb=False)).pack(fill=tk.X, pady=2)
        ttk.Button(left, text="Show histogram (RGB)", command=lambda: show_histogram(self.cv_img, separate_rgb=True)).pack(fill=tk.X, pady=2)
        ttk.Button(left, text="Equalize (global)", command=lambda: self.apply_hist_eq('global')).pack(fill=tk.X, pady=2)
        ttk.Button(left, text="Equalize (CLAHE)", command=lambda: self.apply_hist_eq('clahe')).pack(fill=tk.X, pady=2)

        ttk.Separator(left).pack(fill=tk.X, pady=6)
        # Linear contrast
        ttk.Label(left, text="Linear contrast:").pack(anchor="w")
        alpha_label = ttk.Label(left, text="Alpha (1.0):")
        alpha_label.pack(anchor="w")
        self.alpha_var = tk.DoubleVar(value=1.0)
        alpha_scale = ttk.Scale(left, from_=0.2, to=4.0, variable=self.alpha_var, orient=tk.HORIZONTAL, command=lambda e: alpha_label.config(text=f"Alpha ({self.alpha_var.get():.2f}):"))
        alpha_scale.pack(fill=tk.X)
        beta_label = ttk.Label(left, text="Beta (0):")
        beta_label.pack(anchor="w")
        self.beta_var = tk.IntVar(value=0)
        beta_scale = ttk.Scale(left, from_=-100, to=100, variable=self.beta_var, orient=tk.HORIZONTAL, command=lambda e: beta_label.config(text=f"Beta ({self.beta_var.get():.0f}):"))
        beta_scale.pack(fill=tk.X)
        ttk.Button(left, text="Apply linear contrast", command=self.apply_linear).pack(fill=tk.X, pady=4)

        ttk.Separator(left).pack(fill=tk.X, pady=6)
        # Segmentation
        ttk.Label(left, text="Segmentation:").pack(anchor="w")
        seg_frame = ttk.Frame(left)
        seg_frame.pack(fill=tk.X)
        ttk.Button(seg_frame, text="Global (Otsu)", command=lambda: self.apply_seg('global')).pack(fill=tk.X, pady=2)
        ttk.Button(seg_frame, text="Adaptive (Mean)", command=lambda: self.apply_seg('adaptive_mean')).pack(fill=tk.X, pady=2)
        ttk.Button(seg_frame, text="Adaptive (Gaussian)", command=lambda: self.apply_seg('adaptive_gauss')).pack(fill=tk.X, pady=2)
        ttk.Button(seg_frame, text="Watershed (example)", command=lambda: self.apply_seg('watershed')).pack(fill=tk.X, pady=2)

        ttk.Separator(left).pack(fill=tk.X, pady=6)
        # Detection
        ttk.Label(left, text="Detection:").pack(anchor="w")
        ttk.Button(left, text="Detect keypoints (ORB)", command=lambda: self.apply_detect('keypoints')).pack(fill=tk.X, pady=2)
        ttk.Button(left, text="Detect lines (Hough)", command=lambda: self.apply_detect('lines')).pack(fill=tk.X, pady=2)
        ttk.Button(left, text="Detect brightness jumps (Sobel)", command=lambda: self.apply_detect('jumps_sobel')).pack(fill=tk.X, pady=2)
        ttk.Button(left, text="Detect brightness jumps (Laplacian)", command=lambda: self.apply_detect('jumps_lap')).pack(fill=tk.X, pady=2)
        ttk.Button(left, text="Detect edges (Canny)", command=lambda: self.apply_detect('canny')).pack(fill=tk.X, pady=2)

        ttk.Separator(left).pack(fill=tk.X, pady=6)
        ttk.Button(left, text="Reset to original", command=self.reset_to_original).pack(fill=tk.X, pady=2)
        ttk.Button(left, text="Auto-generate test variants", command=self.generate_test_variants).pack(fill=tk.X, pady=2)

        # Right: display
        self.display_label = ttk.Label(right, text="No image loaded", anchor="center")
        self.display_label.pack(fill=tk.BOTH, expand=True)
        self.display_label.bind("<Configure>", lambda e: self.redraw())

        # Status bar
        self.status = tk.StringVar(value="Ready")
        ttk.Label(root, textvariable=self.status, relief=tk.SUNKEN, anchor='w').pack(fill=tk.X, side=tk.BOTTOM)

    # Image IO and UI
    def load_image(self):
        path = filedialog.askopenfilename(title="Open image", filetypes=[("Images","*.png;*.jpg;*.jpeg;*.bmp;*.tif;*.tiff"),("All files","*.*")])
        if not path:
            return
        img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if img is None:
            messagebox.showerror("Error", "Can't load the image.")
            return
        self.orig_img = img.copy()
        self.cv_img = img.copy()
        self.result_img = None
        self.status.set(f"Loaded: {os.path.basename(path)} — {self.cv_img.shape[1]}x{self.cv_img.shape[0]}")
        self.redraw()

    def save_result(self):
        if self.result_img is None and self.cv_img is None:
            messagebox.showinfo("Saving", "No result for saving")
            return
        img_to_save = self.result_img if self.result_img is not None else self.cv_img
        path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG","*.png"),("JPEG","*.jpg;*.jpeg"),("BMP","*.bmp")])
        if not path:
            return
        ext = os.path.splitext(path)[1].lower()
        ext2 = ext[1:]
        ret, buf = cv2.imencode(ext, img_to_save)
        if not ret:
            messagebox.showerror("Error", "No file for saving.")
            return
        buf.tofile(path)
        self.status.set(f"Saved to {path}")

    def redraw(self):
        img = self.result_img if self.result_img is not None else self.cv_img
        if img is None:
            self.display_label.config(image='', text="No image loaded")
            return
        w = self.display_label.winfo_width() or 600
        h = self.display_label.winfo_height() or 400
        pil = cv2_to_pil(img)
        pil.thumbnail((w-10, h-10))
        self.tkimg = ImageTk.PhotoImage(pil)
        self.display_label.config(image=self.tkimg, text='')

    # Action handlers
    def apply_linear(self):
        if self.cv_img is None:
            return
        a = float(self.alpha_var.get())
        b = int(self.beta_var.get())
        self.result_img = linear_contrast(self.cv_img, alpha=a, beta=b)
        self.status.set(f"Applied linear contrast α={a:.2f}, β={b}")
        self.redraw()

    def apply_hist_eq(self, mode='global'):
        if self.cv_img is None:
            return
        self.result_img = histogram_equalize(self.cv_img, mode=mode)
        self.status.set(f"Applied histogram equalization: {mode}")
        self.redraw()

    def apply_seg(self, typ='global'):
        if self.cv_img is None:
            return
        if typ == 'watershed':
            out = segmentation_watershed(self.cv_img)
            self.result_img = out
            self.status.set("Applied watershed segmentation")
        else:
            if typ == 'global':
                th = segmentation_threshold(self.cv_img, method='global')
            elif typ == 'adaptive_mean':
                th = segmentation_threshold(self.cv_img, method='adaptive_mean')
            else:
                th = segmentation_threshold(self.cv_img, method='adaptive_gauss')
            self.result_img = cv2.cvtColor(th, cv2.COLOR_GRAY2BGR)
            self.status.set(f"Applied segmentation: {typ}")
        self.redraw()

    def apply_detect(self, mode='keypoints'):
        if self.cv_img is None:
            return
        if mode == 'keypoints':
            out, kps = detect_keypoints(self.cv_img, method='ORB')
            self.result_img = out
            self.status.set(f"Detected keypoints (count={len(kps) if kps is not None else 0})")
        elif mode == 'lines':
            out, edges, lines = detect_lines(self.cv_img)
            count = 0 if lines is None else len(lines)
            self.result_img = out
            self.status.set(f"Detected lines (count={count}) — HoughLinesP")
        elif mode == 'jumps_sobel':
            out, mag, mask = detect_brightness_jumps(self.cv_img, method='Sobel', thresh=60)
            self.result_img = out
            self.status.set("Detected brightness jumps (Sobel magnitude)")
        elif mode == 'jumps_lap':
            out, lap, mask = detect_brightness_jumps(self.cv_img, method='Laplacian', thresh=30)
            self.result_img = out
            self.status.set("Detected brightness jumps (Laplacian)")
        elif mode == 'canny':
            out, edges, _ = detect_lines(self.cv_img)  # detect_lines returns edges too; reuse
            self.result_img = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
            self.status.set("Detected edges (Canny)")
        else:
            self.status.set("Unknown detection mode")
        self.redraw()

    def reset_to_original(self):
        if self.orig_img is None:
            return
        self.cv_img = self.orig_img.copy()
        self.result_img = None
        self.alpha_var.set(1.0)
        self.beta_var.set(0)
        self.status.set("Reset to original")
        self.redraw()

    def generate_test_variants(self):
        if self.cv_img is None:
            return
        base = self.cv_img.copy()
        dirname = filedialog.askdirectory(title="Выберите папку для сохранения тестов")
        if not dirname:
            return
        lowc = cv2.convertScaleAbs(base, alpha=0.6, beta=-20)
        blur = cv2.GaussianBlur(base, (7,7), 1.5)
        noise = blur.copy().astype(np.int16)
        g = (np.random.randn(*noise.shape) * 20).astype(np.int16)
        noisy = np.clip(noise + g, 0, 255).astype(np.uint8)
        kernel = np.array([[0,-1,0],[-1,5,-1],[0,-1,0]])
        sharp = cv2.filter2D(base, -1, kernel)
        # Save
        def safe_save(img, fname):
            p = os.path.join(dirname, fname)
            ret, buf = cv2.imencode(os.path.splitext(p)[1] or '.png', img)
            if not ret:
                cv2.imwrite(p, img)
            else:
                buf.tofile(p)
        # ensure default ext
        safe_save(lowc, "test_low_contrast.png")
        safe_save(noisy, "test_blur_noise.png")
        safe_save(sharp, "test_sharp.png")
        messagebox.showinfo("Done", f"Сгенерированы 3 теста в:\n{dirname}")
        self.status.set(f"Generated test variants to {dirname}")

# Main entry
def main():
    root = tk.Tk()
    app = App(root)
    root.geometry("1000x700")
    root.mainloop()

if __name__ == "__main__":
    main()
