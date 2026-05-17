import cv2
import numpy as np
import sys
import os


class SubPixelMeasurement:
    def __init__(self, mm_per_pixel=0.05):
        self.mm_per_pixel = mm_per_pixel
        self.canny_low = 50.0
        self.canny_high = 150.0
        self.gaussian_kernel_size = 5
        self.min_contour_area = 500.0

    def preprocess(self, src):
        gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(
            gray,
            (self.gaussian_kernel_size, self.gaussian_kernel_size),
            1.5
        )
        return gray, blurred

    def detect_edges(self, blurred):
        edges = cv2.Canny(blurred, self.canny_low, self.canny_high, 3, L2gradient=True)
        return edges

    def extract_contours(self, edges):
        raw_contours, _ = cv2.findContours(
            edges.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE
        )
        contours = []
        for c in raw_contours:
            area = cv2.contourArea(c)
            if area > self.min_contour_area:
                contours.append(c)
        return contours

    def find_gasket_contours(self, contours):
        if not contours:
            print("WARNING: no valid contours found")
            return None, None

        infos = []
        for i, c in enumerate(contours):
            if len(c) < 5:
                continue
            ellipse = cv2.fitEllipse(c)
            dia = (ellipse[1][0] + ellipse[1][1]) / 2.0
            infos.append({"index": i, "diameter": dia, "point_count": len(c)})

        if not infos:
            return None, None

        infos.sort(key=lambda x: x["diameter"], reverse=True)

        large_dia = infos[0]["diameter"]
        small_dia = infos[-1]["diameter"]

        best_large = None
        best_small = None
        best_large_pts = 0
        best_small_pts = 0

        for info in infos:
            if abs(info["diameter"] - large_dia) < large_dia * 0.15:
                if info["point_count"] > best_large_pts:
                    best_large = info["index"]
                    best_large_pts = info["point_count"]
            if abs(info["diameter"] - small_dia) < small_dia * 0.15:
                if info["point_count"] > best_small_pts:
                    best_small = info["index"]
                    best_small_pts = info["point_count"]

        outer = contours[best_large] if best_large is not None else None
        inner = None
        if best_large is not None and best_small is not None:
            if large_dia > small_dia * 1.3:
                inner = contours[best_small]
        return outer, inner

    def subpixel_refine(self, gray, contour):
        if len(contour) < 10:
            return np.array(contour, dtype=np.float32).reshape(-1, 2)

        epsilon = 0.5
        approx = cv2.approxPolyDP(contour, epsilon, True)

        corners_f = approx.astype(np.float32).reshape(-1, 2)

        win_size = (7, 7)
        zero_zone = (-1, -1)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 30, 0.001)
        refined = cv2.cornerSubPix(gray, corners_f, win_size, zero_zone, criteria)

        return refined

    def measure_circle(self, gray, contour, label):
        if contour is None or len(contour) < 5:
            print(f"WARNING: {label} contour points insufficient for fitting")
            return None

        refined = self.subpixel_refine(gray, contour)

        if len(refined) >= 5:
            ellipse = cv2.fitEllipse(refined)
        else:
            contour_f = contour.astype(np.float32).reshape(-1, 2)
            ellipse = cv2.fitEllipse(contour_f)

        center = ellipse[0]
        major = ellipse[1][0]
        minor = ellipse[1][1]
        avg_diameter_px = (major + minor) / 2.0
        radius_px = avg_diameter_px / 2.0
        radius_mm = radius_px * self.mm_per_pixel
        diameter_mm = radius_mm * 2.0

        print(f"[{label}] fitted ellipse:")
        print(f"  center: ({center[0]:.2f}, {center[1]:.2f})")
        print(f"  major axis: {major:.2f} px, minor axis: {minor:.2f} px")
        print(f"  avg diameter (px): {avg_diameter_px:.4f} px")
        print(f"  avg diameter (mm): {diameter_mm:.4f} mm")

        return {
            "center": center,
            "radius_px": radius_px,
            "radius_mm": radius_mm,
            "diameter_mm": diameter_mm,
            "ellipse": ellipse,
            "refined_points": refined,
        }

    @staticmethod
    def draw_cross(image, center, size, color, thickness=1):
        cx, cy = int(center[0]), int(center[1])
        cv2.line(image, (cx - size, cy), (cx + size, cy), color, thickness, cv2.LINE_AA)
        cv2.line(image, (cx, cy - size), (cx, cy + size), color, thickness, cv2.LINE_AA)

    def draw_results(self, image, outer, inner):
        green = (0, 255, 0)
        yellow = (0, 255, 255)
        white = (255, 255, 255)
        font = cv2.FONT_HERSHEY_SIMPLEX

        if outer:
            cv2.ellipse(image, outer["ellipse"], green, 2, cv2.LINE_AA)
            cv2.circle(image, (int(outer["center"][0]), int(outer["center"][1])),
                       4, green, -1, cv2.LINE_AA)
            self.draw_cross(image, outer["center"], 10, green, 2)

            text = f"Outer Dia: {outer['diameter_mm']:.3f} mm"
            cv2.putText(image, text,
                        (int(outer["center"][0]) - 80, int(outer["center"][1]) - 30),
                        font, 0.6, yellow, 2, cv2.LINE_AA)

            text_r = f"R={outer['radius_px']:.1f} px"
            cv2.putText(image, text_r,
                        (int(outer["center"][0]) - 50, int(outer["center"][1]) + 10),
                        font, 0.5, white, 1, cv2.LINE_AA)

        if inner:
            cv2.ellipse(image, inner["ellipse"], green, 2, cv2.LINE_AA)
            cv2.circle(image, (int(inner["center"][0]), int(inner["center"][1])),
                       4, green, -1, cv2.LINE_AA)
            self.draw_cross(image, inner["center"], 10, green, 2)

            text = f"Inner Dia: {inner['diameter_mm']:.3f} mm"
            cv2.putText(image, text,
                        (int(inner["center"][0]) - 80, int(inner["center"][1]) - 30),
                        font, 0.6, yellow, 2, cv2.LINE_AA)

            text_r = f"R={inner['radius_px']:.1f} px"
            cv2.putText(image, text_r,
                        (int(inner["center"][0]) - 50, int(inner["center"][1]) + 10),
                        font, 0.5, white, 1, cv2.LINE_AA)

        calib = f"Calibration: {self.mm_per_pixel:.3f} mm/px"
        cv2.putText(image, calib, (15, 30), font, 0.6, white, 1, cv2.LINE_AA)
        cv2.putText(image, "Sub-Pixel Measurement System",
                    (15, 55), font, 0.55, (200, 200, 200), 1, cv2.LINE_AA)

    def measure(self, image_path):
        src = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if src is None:
            print(f"ERROR: cannot read image {image_path}")
            return None

        print(f"Image size: {src.shape[1]} x {src.shape[0]}")
        print(f"Calibration: {self.mm_per_pixel} mm/pixel")

        gray, blurred = self.preprocess(src)
        edges = self.detect_edges(blurred)
        contours = self.extract_contours(edges)

        print(f"Detected {len(contours)} valid contours")

        outer_contour, inner_contour = self.find_gasket_contours(contours)

        annotated = src.copy()
        outer_result = None
        inner_result = None

        if outer_contour is not None:
            outer_result = self.measure_circle(gray, outer_contour, "outer circle")

        if inner_contour is not None:
            inner_result = self.measure_circle(gray, inner_contour, "inner hole")

        self.draw_results(annotated, outer_result, inner_result)

        result = {
            "outer_circle": outer_result,
            "inner_circle": inner_result,
            "calibration_factor": self.mm_per_pixel,
            "annotated_image": annotated,
        }
        return result

    def save_annotated_image(self, output_path, result):
        if result is None or result["annotated_image"] is None:
            print("ERROR: annotated image is empty, cannot save")
            return False
        return cv2.imwrite(output_path, result["annotated_image"])

    def print_report(self, result):
        if result is None:
            return

        print()
        print("=" * 52)
        print("   SUB-PIXEL HIGH PRECISION MEASUREMENT REPORT")
        print("=" * 52)
        print(f"   Calibration: {self.mm_per_pixel:.3f} mm/pixel")
        print("=" * 52)

        outer = result["outer_circle"]
        inner = result["inner_circle"]

        if outer:
            print(f"   OUTER CIRCLE:")
            print(f"     Center: ({outer['center'][0]:.2f}, {outer['center'][1]:.2f}) px")
            print(f"     Diameter: {outer['diameter_mm']:.4f} mm")
            print(f"     Radius (px): {outer['radius_px']:.4f} px")

        if inner:
            print(f"   INNER HOLE:")
            print(f"     Center: ({inner['center'][0]:.2f}, {inner['center'][1]:.2f}) px")
            print(f"     Diameter: {inner['diameter_mm']:.4f} mm")
            print(f"     Radius (px): {inner['radius_px']:.4f} px")

        print("=" * 52)
        print()


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_input = os.path.join(script_dir, "..", "images", "gasket_test.png")
    default_output = os.path.join(script_dir, "..", "images", "gasket_measured.png")

    input_image = default_input
    output_image = default_output

    if len(sys.argv) >= 2:
        input_image = sys.argv[1]
    if len(sys.argv) >= 3:
        output_image = sys.argv[2]

    print("=" * 50)
    print("  OpenCV High-Precision Sub-Pixel Measurement")
    print("  (Python Verification Version)")
    print("=" * 50)
    print()
    print(f"Input:  {input_image}")
    print(f"Output: {output_image}")
    print()

    measurer = SubPixelMeasurement(mm_per_pixel=0.05)
    measurer.canny_low = 40.0
    measurer.canny_high = 120.0
    measurer.gaussian_kernel_size = 5

    result = measurer.measure(input_image)

    if result is None:
        print("Measurement FAILED.")
        return 1

    measurer.print_report(result)

    if measurer.save_annotated_image(output_image, result):
        print(f"Annotated image saved to: {output_image}")
    else:
        print("Failed to save annotated image.")

    return 0


if __name__ == "__main__":
    sys.exit(main())