"""
MathOCR - Image to Mathematical Shape Extractor
Gradio Web Interface with Shape Playground
"""

import gradio as gr
import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt
import io
import tempfile
import os

from shape_extractor import (
    ShapeExtractor, 
    create_visualization, 
    format_equations_text
)


# Initialize extractor
extractor = ShapeExtractor(target_size=512)

# Global state for sharing data between tabs
current_result = {"points": None, "tck": None}


def rdp_simplify(points: np.ndarray, epsilon: float) -> np.ndarray:
    """Ramer-Douglas-Peucker algorithm for curve simplification."""
    if len(points) < 3:
        return points
    
    # Find point with maximum distance from line between first and last
    start, end = points[0], points[-1]
    
    # Line vector
    line_vec = end - start
    line_len = np.linalg.norm(line_vec)
    
    if line_len == 0:
        return np.array([start, end])
    
    line_unit = line_vec / line_len
    
    # Calculate perpendicular distances
    vec_to_points = points - start
    proj_lengths = np.dot(vec_to_points, line_unit)
    proj_points = start + np.outer(proj_lengths, line_unit)
    distances = np.linalg.norm(points - proj_points, axis=1)
    
    max_idx = np.argmax(distances)
    max_dist = distances[max_idx]
    
    if max_dist > epsilon:
        # Recursive simplification
        left = rdp_simplify(points[:max_idx + 1], epsilon)
        right = rdp_simplify(points[max_idx:], epsilon)
        return np.vstack([left[:-1], right])
    else:
        return np.array([start, end])


def points_to_svg_path(points: np.ndarray, width: int = 200, height: int = 200) -> str:
    """Convert points to SVG path string."""
    # Scale points from [-1, 1] to SVG coordinates
    scaled = points.copy()
    scaled[:, 0] = (scaled[:, 0] + 1) * width / 2
    scaled[:, 1] = (scaled[:, 1] + 1) * height / 2
    
    # Build path
    path_parts = [f"M {scaled[0, 0]:.2f} {scaled[0, 1]:.2f}"]
    for pt in scaled[1:]:
        path_parts.append(f"L {pt[0]:.2f} {pt[1]:.2f}")
    path_parts.append("Z")  # Close path
    
    return " ".join(path_parts)


def create_svg(points: np.ndarray, width: int = 200, height: int = 200, 
               stroke_color: str = "#000000", stroke_width: float = 1.5) -> str:
    """Create complete SVG from points."""
    path_d = points_to_svg_path(points, width, height)
    
    svg = f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <path d="{path_d}" fill="none" stroke="{stroke_color}" stroke-width="{stroke_width}" stroke-linecap="round" stroke-linejoin="round"/>
</svg>'''
    return svg


def process_image(
    input_image: np.ndarray,
    smoothing: float,
    num_points: int
) -> tuple:
    """Process uploaded image and return results."""
    global current_result
    
    if input_image is None:
        current_result = {"points": None, "tck": None}
        return None, "Please upload an image.", None
    
    # Convert PIL/numpy to BGR for OpenCV
    if isinstance(input_image, Image.Image):
        input_image = np.array(input_image)
    
    if len(input_image.shape) == 2:
        input_image = cv2.cvtColor(input_image, cv2.COLOR_GRAY2BGR)
    elif input_image.shape[2] == 4:
        input_image = cv2.cvtColor(input_image, cv2.COLOR_RGBA2BGR)
    elif input_image.shape[2] == 3:
        input_image = cv2.cvtColor(input_image, cv2.COLOR_RGB2BGR)
    
    result = extractor.process_image(
        input_image,
        smoothing=smoothing,
        num_output_points=int(num_points)
    )
    
    if result is None:
        current_result = {"points": None, "tck": None}
        return None, "Could not extract shape. Ensure image has a clear object on plain background.", None
    
    # Store for playground
    current_result = {"points": result.fitted_points, "tck": result.spline_tck}
    
    fig = create_visualization(result, "Shape Extraction Result")
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=150, bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    buf.seek(0)
    plot_image = Image.open(buf)
    plt.close(fig)
    
    equations = extractor.generate_equations(result.spline_tck)
    equations_text = format_equations_text(equations)
    points_text = generate_points_csv(result)
    
    return plot_image, equations_text, points_text


def generate_points_csv(result) -> str:
    """Generate CSV of sampled points."""
    lines = ["t,x,y"]
    indices = np.linspace(0, len(result.t_values) - 1, 50, dtype=int)
    for idx in indices:
        t = result.t_values[idx]
        x = result.fitted_points[idx, 0]
        y = result.fitted_points[idx, 1]
        lines.append(f"{t:.4f},{x:.6f},{y:.6f}")
    return "\n".join(lines)


def create_demo_shapes():
    """Create demo shape images for testing."""
    shapes = []
    
    img = np.ones((256, 256, 3), dtype=np.uint8) * 255
    cv2.circle(img, (128, 128), 80, (0, 0, 0), -1)
    shapes.append(("Circle", img))
    
    img = np.ones((256, 256, 3), dtype=np.uint8) * 255
    cv2.rectangle(img, (60, 80), (196, 176), (0, 0, 0), -1)
    shapes.append(("Rectangle", img))
    
    img = np.ones((256, 256, 3), dtype=np.uint8) * 255
    pts = np.array([[128, 40], [40, 200], [216, 200]], np.int32)
    cv2.fillPoly(img, [pts], (0, 0, 0))
    shapes.append(("Triangle", img))
    
    img = np.ones((256, 256, 3), dtype=np.uint8) * 255
    cx, cy, r_out, r_in = 128, 128, 90, 40
    pts = []
    for i in range(10):
        angle = i * np.pi / 5 - np.pi / 2
        r = r_out if i % 2 == 0 else r_in
        pts.append([int(cx + r * np.cos(angle)), int(cy + r * np.sin(angle))])
    cv2.fillPoly(img, [np.array(pts, np.int32)], (0, 0, 0))
    shapes.append(("Star", img))
    
    return shapes


# ========== PLAYGROUND FUNCTIONS ==========

def playground_visualize(num_samples: int, show_points: bool, show_curve: bool):
    """Visualization with controls."""
    if current_result["points"] is None:
        return None, "⚠️ No shape loaded. Extract a shape first in the main tab."
    
    points = current_result["points"]
    
    # Resample if needed
    if num_samples != len(points):
        indices = np.linspace(0, len(points) - 1, num_samples, dtype=int)
        display_points = points[indices]
    else:
        display_points = points
    
    fig, ax = plt.subplots(figsize=(8, 8))
    
    if show_curve:
        ax.plot(display_points[:, 0], display_points[:, 1], 'b-', linewidth=2, label='Curve')
    
    if show_points:
        ax.scatter(display_points[:, 0], display_points[:, 1], c='red', s=20, zorder=5, label='Points')
    
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-1.2, 1.2)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.invert_yaxis()
    ax.set_title(f"Shape Visualization ({len(display_points)} points)")
    
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=150, bbox_inches='tight', facecolor='white')
    buf.seek(0)
    img = Image.open(buf)
    plt.close(fig)
    
    return img, f"✅ Displaying {len(display_points)} points"


def playground_simplify(epsilon: float):
    """Apply RDP simplification."""
    if current_result["points"] is None:
        return None, "⚠️ No shape loaded.", ""
    
    original = current_result["points"]
    simplified = rdp_simplify(original, epsilon)
    
    fig, ax = plt.subplots(figsize=(8, 8))
    
    ax.plot(original[:, 0], original[:, 1], 'b-', linewidth=1, alpha=0.5, label=f'Original ({len(original)} pts)')
    ax.plot(simplified[:, 0], simplified[:, 1], 'r-', linewidth=2, label=f'Simplified ({len(simplified)} pts)')
    ax.scatter(simplified[:, 0], simplified[:, 1], c='red', s=30, zorder=5)
    
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-1.2, 1.2)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.invert_yaxis()
    ax.set_title(f"RDP Simplification (ε = {epsilon})")
    
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=150, bbox_inches='tight', facecolor='white')
    buf.seek(0)
    img = Image.open(buf)
    plt.close(fig)
    
    stats = f"""
╔══════════════════════════════════════╗
║     SIMPLIFICATION RESULTS           ║
╠══════════════════════════════════════╣
║  Original points:    {len(original):>6}          ║
║  Simplified points:  {len(simplified):>6}          ║
║  Reduction:          {100*(1-len(simplified)/len(original)):>5.1f}%         ║
║  Epsilon:            {epsilon:>6.4f}         ║
╚══════════════════════════════════════╝
"""
    
    # Generate simplified points CSV
    lines = ["x,y"]
    for pt in simplified:
        lines.append(f"{pt[0]:.6f},{pt[1]:.6f}")
    points_csv = "\n".join(lines)
    
    return img, stats, points_csv


def playground_svg_export(epsilon: float, stroke_width: float, stroke_color: str):
    """Export to SVG."""
    if current_result["points"] is None:
        return "⚠️ No shape loaded.", None, None
    
    original = current_result["points"]
    simplified = rdp_simplify(original, epsilon)
    
    svg_content = create_svg(simplified, 200, 200, stroke_color, stroke_width)
    
    # Save to temp file for download
    temp_file = tempfile.NamedTemporaryFile(mode='w', suffix='.svg', delete=False)
    temp_file.write(svg_content)
    temp_file.close()
    
    # Create preview HTML
    preview_html = f'''
    <div style="background: #f0f0f0; padding: 20px; border-radius: 10px; text-align: center;">
        <h4>SVG Preview</h4>
        <div style="background: white; display: inline-block; padding: 10px; border: 1px solid #ccc;">
            {svg_content}
        </div>
        <p style="margin-top: 10px; color: #666;">Points: {len(simplified)} | Stroke: {stroke_width}px</p>
    </div>
    '''
    
    return preview_html, svg_content, temp_file.name


def playground_geometry():
    """Analyze geometry of the shape."""
    if current_result["points"] is None:
        return None, "⚠️ No shape loaded."
    
    points = current_result["points"]
    
    # Calculate geometric properties
    # Centroid
    centroid = np.mean(points, axis=0)
    
    # Bounding box
    min_pt = np.min(points, axis=0)
    max_pt = np.max(points, axis=0)
    bbox_width = max_pt[0] - min_pt[0]
    bbox_height = max_pt[1] - min_pt[1]
    
    # Perimeter (approximate)
    diffs = np.diff(points, axis=0, append=[points[0]])
    perimeter = np.sum(np.linalg.norm(diffs, axis=1))
    
    # Area (shoelace formula)
    x, y = points[:, 0], points[:, 1]
    area = 0.5 * np.abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
    
    # Circularity: 4π × Area / Perimeter²
    circularity = (4 * np.pi * area) / (perimeter ** 2) if perimeter > 0 else 0
    
    # Aspect ratio
    aspect_ratio = bbox_width / bbox_height if bbox_height > 0 else 1
    
    # Create visualization
    fig, ax = plt.subplots(figsize=(8, 8))
    
    ax.plot(points[:, 0], points[:, 1], 'b-', linewidth=2)
    ax.scatter(*centroid, c='red', s=100, marker='x', linewidths=3, label='Centroid', zorder=10)
    
    # Draw bounding box
    rect = plt.Rectangle(min_pt, bbox_width, bbox_height, 
                         fill=False, edgecolor='green', linestyle='--', linewidth=2, label='Bounding Box')
    ax.add_patch(rect)
    
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-1.3, 1.3)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.invert_yaxis()
    ax.set_title("Geometric Analysis")
    
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=150, bbox_inches='tight', facecolor='white')
    buf.seek(0)
    img = Image.open(buf)
    plt.close(fig)
    
    stats = f"""
╔══════════════════════════════════════════════╗
║          GEOMETRIC ANALYSIS                  ║
╠══════════════════════════════════════════════╣
║  Centroid:        ({centroid[0]:>7.4f}, {centroid[1]:>7.4f})    ║
║  Bounding Box:    {bbox_width:>7.4f} × {bbox_height:>7.4f}        ║
║  Aspect Ratio:    {aspect_ratio:>7.4f}                   ║
║  Perimeter:       {perimeter:>7.4f}                   ║
║  Area:            {area:>7.4f}                   ║
║  Circularity:     {circularity:>7.4f}  (1.0 = circle)   ║
║  Total Points:    {len(points):>7}                   ║
╚══════════════════════════════════════════════╝
"""
    
    return img, stats


def playground_transform(scale: float, rotate: float, translate_x: float, translate_y: float):
    """Apply transformations to shape."""
    if current_result["points"] is None:
        return None, "⚠️ No shape loaded."
    
    points = current_result["points"].copy()
    
    # Apply rotation (around origin)
    theta = np.radians(rotate)
    rot_matrix = np.array([
        [np.cos(theta), -np.sin(theta)],
        [np.sin(theta), np.cos(theta)]
    ])
    rotated = points @ rot_matrix.T
    
    # Apply scale
    scaled = rotated * scale
    
    # Apply translation
    translated = scaled + np.array([translate_x, translate_y])
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    
    # Original
    axes[0].plot(points[:, 0], points[:, 1], 'b-', linewidth=2)
    axes[0].set_xlim(-1.5, 1.5)
    axes[0].set_ylim(-1.5, 1.5)
    axes[0].set_aspect('equal')
    axes[0].grid(True, alpha=0.3)
    axes[0].set_title("Original")
    axes[0].invert_yaxis()
    
    # Transformed
    axes[1].plot(translated[:, 0], translated[:, 1], 'r-', linewidth=2)
    axes[1].set_xlim(-1.5, 1.5)
    axes[1].set_ylim(-1.5, 1.5)
    axes[1].set_aspect('equal')
    axes[1].grid(True, alpha=0.3)
    axes[1].set_title(f"Transformed (scale={scale}, rot={rotate}°)")
    axes[1].invert_yaxis()
    
    plt.tight_layout()
    
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=150, bbox_inches='tight', facecolor='white')
    buf.seek(0)
    img = Image.open(buf)
    plt.close(fig)
    
    info = f"✅ Applied: Scale {scale}x | Rotate {rotate}° | Translate ({translate_x}, {translate_y})"
    
    return img, info


# ========== BUILD INTERFACE ==========

with gr.Blocks(title="MathOCR - Shape Extractor") as demo:
    
    gr.Markdown("# 🧠 MathOCR - Image to Mathematical Shape Extractor")
    
    with gr.Tabs():
        # ========== TAB 1: EXTRACTION ==========
        with gr.TabItem("🔍 Shape Extraction"):
            gr.Markdown("""
            Upload an image with a **single object on a plain background** to extract its mathematical shape representation.
            """)
            
            with gr.Row():
                with gr.Column(scale=1):
                    input_image = gr.Image(
                        label="Upload Image",
                        type="numpy",
                        sources=["upload", "clipboard"]
                    )
                    
                    with gr.Accordion("⚙️ Parameters", open=True):
                        smoothing = gr.Slider(
                            minimum=0.0, maximum=1.0, value=0.0, step=0.01,
                            label="Smoothing Factor",
                            info="0 = exact fit, higher = smoother curve"
                        )
                        num_points = gr.Slider(
                            minimum=100, maximum=1000, value=500, step=50,
                            label="Output Points"
                        )
                    
                    process_btn = gr.Button("🔍 Extract Shape", variant="primary", size="lg")
                
                with gr.Column(scale=2):
                    output_plot = gr.Image(label="Visualization")
            
            with gr.Row():
                with gr.Column():
                    equations_output = gr.Textbox(label="📐 Parametric Equations", lines=15)
                    copy_eq_btn = gr.Button("📋 Copy Equations", size="sm")
                
                with gr.Column():
                    points_output = gr.Textbox(label="📊 Sample Points (CSV)", lines=15)
                    copy_pts_btn = gr.Button("📋 Copy Points", size="sm")
            
            copy_eq_btn.click(fn=None, inputs=[equations_output], outputs=[], 
                             js="(text) => { navigator.clipboard.writeText(text); }")
            copy_pts_btn.click(fn=None, inputs=[points_output], outputs=[], 
                              js="(text) => { navigator.clipboard.writeText(text); }")
            
            gr.Markdown("### 🎨 Try Demo Shapes")
            demo_shapes = create_demo_shapes()
            demo_images = {name: cv2.cvtColor(img, cv2.COLOR_BGR2RGB) for name, img in demo_shapes}
            
            def load_demo_circle(): return demo_images["Circle"]
            def load_demo_rectangle(): return demo_images["Rectangle"]
            def load_demo_triangle(): return demo_images["Triangle"]
            def load_demo_star(): return demo_images["Star"]
            
            with gr.Row():
                btn_circle = gr.Button("Circle", size="sm")
                btn_rect = gr.Button("Rectangle", size="sm")
                btn_tri = gr.Button("Triangle", size="sm")
                btn_star = gr.Button("Star", size="sm")
            
            btn_circle.click(fn=load_demo_circle, inputs=[], outputs=[input_image])
            btn_rect.click(fn=load_demo_rectangle, inputs=[], outputs=[input_image])
            btn_tri.click(fn=load_demo_triangle, inputs=[], outputs=[input_image])
            btn_star.click(fn=load_demo_star, inputs=[], outputs=[input_image])
            
            process_btn.click(fn=process_image, inputs=[input_image, smoothing, num_points],
                            outputs=[output_plot, equations_output, points_output])
            input_image.change(fn=process_image, inputs=[input_image, smoothing, num_points],
                             outputs=[output_plot, equations_output, points_output])
        
        # ========== TAB 2: PLAYGROUND ==========
        with gr.TabItem("🎮 Shape Playground"):
            gr.Markdown("""
            ## 🎮 Shape Playground
            Manipulate, analyze, and export the extracted shape. **Extract a shape first** in the main tab!
            """)
            
            with gr.Tabs():
                # ----- Visualization -----
                with gr.TabItem("📊 Visualization"):
                    with gr.Row():
                        with gr.Column(scale=1):
                            viz_samples = gr.Slider(50, 1000, 500, step=10, label="Sample Points")
                            viz_show_points = gr.Checkbox(True, label="Show Points")
                            viz_show_curve = gr.Checkbox(True, label="Show Curve")
                            viz_btn = gr.Button("🔄 Update Visualization", variant="primary")
                        with gr.Column(scale=2):
                            viz_output = gr.Image(label="Visualization")
                            viz_status = gr.Textbox(label="Status", lines=1)
                    
                    viz_btn.click(fn=playground_visualize, 
                                 inputs=[viz_samples, viz_show_points, viz_show_curve],
                                 outputs=[viz_output, viz_status])
                
                # ----- Simplification -----
                with gr.TabItem("✂️ Simplification"):
                    gr.Markdown("**Ramer-Douglas-Peucker Algorithm** - Reduce points while preserving shape")
                    with gr.Row():
                        with gr.Column(scale=1):
                            simp_epsilon = gr.Slider(0.001, 0.2, 0.02, step=0.001, 
                                                    label="Epsilon (tolerance)")
                            simp_btn = gr.Button("✂️ Simplify", variant="primary")
                            simp_stats = gr.Textbox(label="Statistics", lines=10)
                        with gr.Column(scale=2):
                            simp_output = gr.Image(label="Simplified Shape")
                            simp_points = gr.Textbox(label="Simplified Points (CSV)", lines=8)
                            copy_simp_btn = gr.Button("📋 Copy Simplified Points", size="sm")
                    
                    simp_btn.click(fn=playground_simplify, inputs=[simp_epsilon],
                                  outputs=[simp_output, simp_stats, simp_points])
                    copy_simp_btn.click(fn=None, inputs=[simp_points], outputs=[],
                                       js="(text) => { navigator.clipboard.writeText(text); }")
                
                # ----- SVG Export -----
                with gr.TabItem("🎨 SVG Export"):
                    gr.Markdown("**Export shape as SVG** for use in design tools")
                    with gr.Row():
                        with gr.Column(scale=1):
                            svg_epsilon = gr.Slider(0.001, 0.2, 0.02, step=0.001, 
                                                   label="Simplification Epsilon")
                            svg_stroke = gr.Slider(0.5, 5.0, 1.5, step=0.1, label="Stroke Width")
                            svg_color = gr.ColorPicker(value="#000000", label="Stroke Color")
                            svg_btn = gr.Button("🎨 Generate SVG", variant="primary")
                        with gr.Column(scale=2):
                            svg_preview = gr.HTML(label="SVG Preview")
                            svg_code = gr.Textbox(label="SVG Code", lines=8)
                            svg_download = gr.File(label="Download SVG")
                            copy_svg_btn = gr.Button("📋 Copy SVG Code", size="sm")
                    
                    svg_btn.click(fn=playground_svg_export, 
                                 inputs=[svg_epsilon, svg_stroke, svg_color],
                                 outputs=[svg_preview, svg_code, svg_download])
                    copy_svg_btn.click(fn=None, inputs=[svg_code], outputs=[],
                                      js="(text) => { navigator.clipboard.writeText(text); }")
                
                # ----- Geometry -----
                with gr.TabItem("📐 Geometry"):
                    gr.Markdown("**Geometric Analysis** - Calculate shape properties")
                    with gr.Row():
                        with gr.Column(scale=1):
                            geo_btn = gr.Button("📐 Analyze Geometry", variant="primary")
                            geo_stats = gr.Textbox(label="Geometric Properties", lines=12)
                        with gr.Column(scale=2):
                            geo_output = gr.Image(label="Geometry Visualization")
                    
                    geo_btn.click(fn=playground_geometry, inputs=[], outputs=[geo_output, geo_stats])
                
                # ----- Transformations -----
                with gr.TabItem("🔄 Transformations"):
                    gr.Markdown("**Apply Transformations** - Scale, rotate, translate")
                    with gr.Row():
                        with gr.Column(scale=1):
                            trans_scale = gr.Slider(0.1, 2.0, 1.0, step=0.1, label="Scale")
                            trans_rotate = gr.Slider(-180, 180, 0, step=5, label="Rotation (degrees)")
                            trans_x = gr.Slider(-0.5, 0.5, 0.0, step=0.05, label="Translate X")
                            trans_y = gr.Slider(-0.5, 0.5, 0.0, step=0.05, label="Translate Y")
                            trans_btn = gr.Button("🔄 Apply Transform", variant="primary")
                            trans_info = gr.Textbox(label="Info", lines=1)
                        with gr.Column(scale=2):
                            trans_output = gr.Image(label="Transformed Shape")
                    
                    trans_btn.click(fn=playground_transform, 
                                   inputs=[trans_scale, trans_rotate, trans_x, trans_y],
                                   outputs=[trans_output, trans_info])


if __name__ == "__main__":
    demo.launch()
