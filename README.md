# 🧠 MathOCR - Image to Mathematical Shape Extractor

Convert images of objects into **parametric mathematical curves**. Upload an image with a single object on a plain background, and get a B-spline representation: `x(t), y(t)` where `t ∈ [0,1]`.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8+-green.svg)
![Gradio](https://img.shields.io/badge/Gradio-4.0+-orange.svg)

## ✨ Features

### 🔍 Shape Extraction
- **Automatic boundary detection** using OpenCV
- **B-spline curve fitting** with adjustable smoothing
- **Normalized output** in [-1, 1] coordinate space
- Export parametric equations and sample points

### 🎮 Shape Playground
Interactive tools to manipulate extracted shapes:

| Tool | Description |
|------|-------------|
| 📊 **Visualization** | Toggle points/curve display, adjust sampling |
| ✂️ **Simplification** | Ramer-Douglas-Peucker algorithm to reduce points |
| 🎨 **SVG Export** | Generate downloadable SVG files |
| 📐 **Geometry** | Calculate area, perimeter, circularity, centroid |
| 🔄 **Transformations** | Scale, rotate, and translate shapes |

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/MathOCR.git
cd MathOCR

# Install dependencies
pip install -r requirements.txt

# Run the app
python app.py
```

Then open **http://127.0.0.1:7860** in your browser.

### Requirements

- Python 3.8+
- OpenCV
- NumPy
- SciPy
- Matplotlib
- Gradio
- Pillow

## 📖 How It Works

```
Image → Preprocessing → Contour Extraction → Normalization → Spline Fitting → Output
```

1. **Input**: Accept JPG/PNG image with single object on plain background
2. **Preprocessing**: Grayscale → Gaussian blur → Binary threshold
3. **Contour Extraction**: OpenCV `findContours()` to get boundary points
4. **Normalization**: Center to origin, scale to [-1, 1]
5. **Curve Fitting**: SciPy `splprep()` for B-spline parametric curve
6. **Output**: `x(t), y(t)` coefficients + sample points

## 📸 Screenshots

### Shape Extraction Tab
Extract mathematical representations from images:
- Upload any image with a clear object
- Adjust smoothing and output points
- Get parametric equations instantly

### Shape Playground Tab
Manipulate and export your shapes:
- Simplify curves with RDP algorithm
- Export to SVG for design tools
- Analyze geometric properties
- Apply transformations

## 🎯 Use Cases

- **Mathematical visualization** - Convert real objects to mathematical curves
- **Design workflows** - Extract shapes for SVG/vector graphics
- **Education** - Understand parametric curves and splines
- **Computer graphics** - Generate curve data for rendering
- **Shape analysis** - Calculate geometric properties

## 📂 Project Structure

```
MathOCR/
├── app.py              # Gradio web interface
├── shape_extractor.py  # Core extraction module
├── requirements.txt    # Python dependencies
├── prompt.md           # Project specification
└── README.md           # This file
```

## ⚠️ Limitations

- **Single object only** - One shape per image
- **Plain background** - Works best with white/solid backgrounds
- **2D silhouettes** - Extracts boundary, not 3D information
- **Approximate output** - Mathematical approximation, not exact

## 🛠️ Tech Stack

- **[OpenCV](https://opencv.org/)** - Image processing and contour detection
- **[SciPy](https://scipy.org/)** - B-spline curve fitting
- **[NumPy](https://numpy.org/)** - Numerical computations
- **[Matplotlib](https://matplotlib.org/)** - Visualization
- **[Gradio](https://gradio.app/)** - Web interface

## 📄 License

MIT License - feel free to use and modify!

## 🤝 Contributing

Contributions welcome! Feel free to:
- Report bugs
- Suggest features
- Submit pull requests

---

Made with ❤️ for mathematical shape extraction
