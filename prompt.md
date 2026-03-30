# 🧠 Image → Mathematical Shape Extractor

## 🎯 Goal
Build a system that takes an image of a **single object on a clean background** and outputs a **mathematical representation of its shape**.

---

## ⚠️ Constraints

- Only **ONE object** per image
- Background is **plain (white or solid color)**
- Focus on **2D shape (silhouette only)**
- Output should be **approximate, not perfect**
- NO object classification
- NO heavy deep learning (keep it fast)

---

## 🧩 Core Idea

Convert: **Image → Boundary → Parametric Curve**

Final representation:
```
x = f(t), y = g(t), where t ∈ [0,1]
```

---

## 🏗️ System Architecture

### 1. Input
- Accept image (jpg/png)
- Resize for consistency (e.g., 512x512)

### 2. Preprocessing
- Convert to grayscale
- Apply Gaussian blur
- Apply binary threshold
- Output: Binary mask (object = white, background = black)

### 3. Contour Extraction
- Use OpenCV `findContours()`
- Output: List of contour points [(x1,y1), (x2,y2), ..., (xn,yn)]

### 4. Contour Processing
- Select largest contour (main object)
- Normalize: Center to origin, Scale to [-1, 1]
- Order points along boundary

### 5. Parametrization
- Define parameter t ∈ [0,1]
- Map points sequentially: t_i = i / N

### 6. Curve Fitting (CORE)
- Use SciPy spline fitting: `splprep()` and `splev()`
- Fit: x(t), y(t)

### 7. Output Representation
- Parametric equations: x(t), y(t)
- Sampled points from fitted curve
- Control points for visualization

### 8. Visualization
- Plot original contour vs fitted curve
- Show overlap for comparison

---

## 🛠️ Tech Stack

- Python
- OpenCV
- NumPy
- SciPy
- Matplotlib
- Gradio (Frontend)

---

## 📦 Usage

```bash
pip install -r requirements.txt
python app.py
```

Then open the Gradio interface in your browser.
