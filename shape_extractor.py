"""
Shape Extractor Module
Extracts mathematical shape representations from images.
"""

import cv2
import numpy as np
from scipy.interpolate import splprep, splev
from dataclasses import dataclass
from typing import Tuple, List, Optional
import matplotlib.pyplot as plt


@dataclass
class ShapeResult:
    """Container for shape extraction results."""
    original_contour: np.ndarray  # Original contour points
    normalized_contour: np.ndarray  # Normalized contour [-1, 1]
    fitted_points: np.ndarray  # Points from spline fit
    spline_tck: tuple  # Spline parameters (t, c, k)
    t_values: np.ndarray  # Parameter values
    num_control_points: int
    smoothing_factor: float


class ShapeExtractor:
    """Extract mathematical shape representation from images."""
    
    def __init__(self, target_size: int = 512):
        self.target_size = target_size
    
    def load_and_resize(self, image: np.ndarray) -> np.ndarray:
        """Resize image while maintaining aspect ratio."""
        h, w = image.shape[:2]
        scale = self.target_size / max(h, w)
        new_w, new_h = int(w * scale), int(h * scale)
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        
        # Pad to square
        canvas = np.ones((self.target_size, self.target_size, 3), dtype=np.uint8) * 255
        y_offset = (self.target_size - new_h) // 2
        x_offset = (self.target_size - new_w) // 2
        canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
        
        return canvas
    
    def preprocess(self, image: np.ndarray, threshold_method: str = "otsu") -> np.ndarray:
        """Convert image to binary mask."""
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Apply Gaussian blur
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Apply threshold
        if threshold_method == "otsu":
            _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        else:
            _, binary = cv2.threshold(blurred, 127, 255, cv2.THRESH_BINARY_INV)
        
        # Clean up with morphological operations
        kernel = np.ones((3, 3), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
        
        return binary
    
    def extract_contour(self, binary_mask: np.ndarray) -> Optional[np.ndarray]:
        """Extract the largest contour from binary mask."""
        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        
        if not contours:
            return None
        
        # Get largest contour
        largest_contour = max(contours, key=cv2.contourArea)
        
        # Reshape to (N, 2)
        contour_points = largest_contour.reshape(-1, 2)
        
        return contour_points
    
    def normalize_contour(self, contour: np.ndarray) -> np.ndarray:
        """Normalize contour to [-1, 1] centered at origin."""
        # Center to origin
        centroid = np.mean(contour, axis=0)
        centered = contour - centroid
        
        # Scale to [-1, 1]
        max_extent = np.max(np.abs(centered))
        if max_extent > 0:
            normalized = centered / max_extent
        else:
            normalized = centered
        
        return normalized
    
    def fit_spline(
        self, 
        contour: np.ndarray, 
        smoothing: float = 0.0,
        num_points: int = 500
    ) -> Tuple[np.ndarray, tuple, np.ndarray]:
        """Fit a parametric spline to the contour."""
        # Subsample if too many points
        if len(contour) > 1000:
            indices = np.linspace(0, len(contour) - 1, 1000, dtype=int)
            contour = contour[indices]
        
        # Prepare data for splprep (needs to be periodic)
        x = contour[:, 0]
        y = contour[:, 1]
        
        # Fit spline (periodic for closed curves)
        try:
            tck, u = splprep([x, y], s=smoothing, per=True, k=3)
        except Exception:
            # Fallback: non-periodic spline
            tck, u = splprep([x, y], s=smoothing, per=False, k=3)
        
        # Evaluate spline at uniform t values
        t_new = np.linspace(0, 1, num_points)
        fitted = splev(t_new, tck)
        fitted_points = np.column_stack(fitted)
        
        return fitted_points, tck, t_new
    
    def generate_equations(self, tck: tuple, precision: int = 4) -> dict:
        """Generate readable parametric equations from spline."""
        t_knots, coeffs, degree = tck
        
        # For display, we'll show the spline form
        equations = {
            "type": "B-spline",
            "degree": degree,
            "num_knots": len(t_knots),
            "x_coefficients": [round(c, precision) for c in coeffs[0]],
            "y_coefficients": [round(c, precision) for c in coeffs[1]],
            "knots": [round(k, precision) for k in t_knots],
            "parameter_range": "[0, 1]"
        }
        
        return equations
    
    def process_image(
        self, 
        image: np.ndarray,
        smoothing: float = 0.0,
        num_output_points: int = 500
    ) -> Optional[ShapeResult]:
        """Full pipeline: image -> mathematical shape."""
        # Resize
        resized = self.load_and_resize(image)
        
        # Preprocess
        binary = self.preprocess(resized)
        
        # Extract contour
        contour = self.extract_contour(binary)
        if contour is None or len(contour) < 10:
            return None
        
        # Normalize
        normalized = self.normalize_contour(contour)
        
        # Fit spline
        fitted, tck, t_vals = self.fit_spline(normalized, smoothing, num_output_points)
        
        return ShapeResult(
            original_contour=contour,
            normalized_contour=normalized,
            fitted_points=fitted,
            spline_tck=tck,
            t_values=t_vals,
            num_control_points=len(tck[1][0]),
            smoothing_factor=smoothing
        )


def create_visualization(result: ShapeResult, title: str = "Shape Extraction") -> plt.Figure:
    """Create matplotlib figure showing extraction results."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Original normalized contour
    ax1 = axes[0]
    ax1.plot(result.normalized_contour[:, 0], result.normalized_contour[:, 1], 
             'b-', linewidth=1, alpha=0.7)
    ax1.set_title("Original Contour (Normalized)")
    ax1.set_xlim(-1.2, 1.2)
    ax1.set_ylim(-1.2, 1.2)
    ax1.set_aspect('equal')
    ax1.grid(True, alpha=0.3)
    ax1.invert_yaxis()  # Match image coordinates
    
    # Fitted spline
    ax2 = axes[1]
    ax2.plot(result.fitted_points[:, 0], result.fitted_points[:, 1], 
             'r-', linewidth=2)
    ax2.set_title("Fitted Parametric Curve")
    ax2.set_xlim(-1.2, 1.2)
    ax2.set_ylim(-1.2, 1.2)
    ax2.set_aspect('equal')
    ax2.grid(True, alpha=0.3)
    ax2.invert_yaxis()
    
    # Overlay comparison
    ax3 = axes[2]
    ax3.plot(result.normalized_contour[:, 0], result.normalized_contour[:, 1], 
             'b-', linewidth=1, alpha=0.5, label='Original')
    ax3.plot(result.fitted_points[:, 0], result.fitted_points[:, 1], 
             'r--', linewidth=2, alpha=0.8, label='Fitted')
    ax3.set_title("Overlay Comparison")
    ax3.set_xlim(-1.2, 1.2)
    ax3.set_ylim(-1.2, 1.2)
    ax3.set_aspect('equal')
    ax3.grid(True, alpha=0.3)
    ax3.legend()
    ax3.invert_yaxis()
    
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    return fig


def format_equations_text(equations: dict) -> str:
    """Format equations dictionary as readable text."""
    lines = [
        "═══════════════════════════════════════════",
        "      PARAMETRIC CURVE REPRESENTATION      ",
        "═══════════════════════════════════════════",
        "",
        f"Curve Type: {equations['type']} (degree {equations['degree']})",
        f"Parameter: t ∈ {equations['parameter_range']}",
        f"Number of control points: {len(equations['x_coefficients'])}",
        "",
        "───────────────────────────────────────────",
        "  x(t) coefficients:",
        "───────────────────────────────────────────",
    ]
    
    # Show first few coefficients
    x_coeffs = equations['x_coefficients'][:10]
    for i, c in enumerate(x_coeffs):
        lines.append(f"  c_x[{i}] = {c}")
    if len(equations['x_coefficients']) > 10:
        lines.append(f"  ... ({len(equations['x_coefficients']) - 10} more)")
    
    lines.extend([
        "",
        "───────────────────────────────────────────",
        "  y(t) coefficients:",
        "───────────────────────────────────────────",
    ])
    
    y_coeffs = equations['y_coefficients'][:10]
    for i, c in enumerate(y_coeffs):
        lines.append(f"  c_y[{i}] = {c}")
    if len(equations['y_coefficients']) > 10:
        lines.append(f"  ... ({len(equations['y_coefficients']) - 10} more)")
    
    lines.extend([
        "",
        "═══════════════════════════════════════════",
        "",
        "To evaluate: use scipy.interpolate.splev(t, tck)",
        "where tck = (knots, [x_coeffs, y_coeffs], degree)",
    ])
    
    return "\n".join(lines)
