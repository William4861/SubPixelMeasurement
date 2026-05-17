import numpy as np
import cv2
import os


def generate_gasket_image(
    width=800,
    height=600,
    outer_radius=200,
    inner_radius=80,
    output_path=None
):
    if output_path is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        output_path = os.path.join(script_dir, "..", "images", "gasket_test.png")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    center_x = width // 2
    center_y = height // 2

    y_coords, x_coords = np.mgrid[0:height, 0:width]
    dist = np.sqrt((x_coords - center_x) ** 2 + (y_coords - center_y) ** 2)

    bg = np.full((height, width), 180, dtype=np.uint8)
    metal = np.full((height, width), 60, dtype=np.uint8)
    hole = np.full((height, width), 175, dtype=np.uint8)

    noise = np.random.normal(0, 3, (height, width)).astype(np.float32)
    noise = cv2.GaussianBlur(noise, (3, 3), 1.0)

    ring_mask = (dist <= outer_radius) & (dist >= inner_radius)
    hole_mask = dist < inner_radius

    gray = bg.copy()
    gray[ring_mask] = metal[ring_mask]
    gray[hole_mask] = hole[hole_mask]

    gray = np.clip(gray.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    result = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    metal_tint = np.random.uniform(0.92, 0.98, (height, width))
    result[:, :, 0] = (result[:, :, 0] * metal_tint * 0.72).astype(np.uint8)
    result[:, :, 1] = (result[:, :, 1] * metal_tint * 0.72).astype(np.uint8)
    result[:, :, 2] = (result[:, :, 2] * metal_tint * 0.78).astype(np.uint8)

    cv2.imwrite(output_path, result)
    print(f"test image generated: {output_path}")
    print(f"image size: {width} x {height}")
    print(f"outer radius (px): {outer_radius}  (expected outer dia: {outer_radius * 2 * 0.05:.2f} mm)")
    print(f"inner radius (px): {inner_radius}  (expected inner dia: {inner_radius * 2 * 0.05:.2f} mm)")
    print(f"center: ({center_x}, {center_y})")
    return result


if __name__ == "__main__":
    img = generate_gasket_image(
        width=800,
        height=600,
        outer_radius=200,
        inner_radius=80,
    )

    print("hint: uncomment below to preview")
    try:
        cv2.namedWindow("Test Image", cv2.WINDOW_NORMAL)
        cv2.imshow("Test Image", img)
        print("press any key to close...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    except cv2.error:
        print("GUI unavailable (headless env), skip preview.")