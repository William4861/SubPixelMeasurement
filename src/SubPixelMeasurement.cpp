#include "SubPixelMeasurement.h"
#include <iostream>
#include <iomanip>
#include <algorithm>
#include <cmath>

SubPixelMeasurement::SubPixelMeasurement(double mm_per_pixel)
    : mm_per_pixel_(mm_per_pixel)
    , canny_low_(50.0)
    , canny_high_(150.0)
    , gaussian_kernel_size_(5)
    , min_contour_area_(500.0)
{
}

void SubPixelMeasurement::setCalibrationFactor(double mm_per_pixel) {
    mm_per_pixel_ = mm_per_pixel;
}

double SubPixelMeasurement::getCalibrationFactor() const {
    return mm_per_pixel_;
}

void SubPixelMeasurement::setCannyThresholds(double low, double high) {
    canny_low_ = low;
    canny_high_ = high;
}

void SubPixelMeasurement::setGaussianKernelSize(int size) {
    if (size % 2 == 0) size += 1;
    if (size < 3) size = 3;
    gaussian_kernel_size_ = size;
}

void SubPixelMeasurement::preprocess(const cv::Mat& src, cv::Mat& gray, cv::Mat& blurred) {
    cv::cvtColor(src, gray, cv::COLOR_BGR2GRAY);
    cv::GaussianBlur(gray, blurred, cv::Size(gaussian_kernel_size_, gaussian_kernel_size_), 1.5);
}

void SubPixelMeasurement::detectEdges(const cv::Mat& blurred, cv::Mat& edges) {
    cv::Canny(blurred, edges, canny_low_, canny_high_, 3, true);
}

void SubPixelMeasurement::extractContours(const cv::Mat& edges,
                                           std::vector<std::vector<cv::Point>>& contours) {
    std::vector<std::vector<cv::Point>> raw_contours;
    cv::findContours(edges.clone(), raw_contours, cv::RETR_LIST, cv::CHAIN_APPROX_NONE);

    contours.clear();
    for (const auto& c : raw_contours) {
        double area = cv::contourArea(c);
        if (area > min_contour_area_) {
            contours.push_back(c);
        }
    }
}

void SubPixelMeasurement::findGasketContours(
    const std::vector<std::vector<cv::Point>>& contours,
    std::vector<cv::Point>& outer_contour,
    std::vector<cv::Point>& inner_contour)
{
    if (contours.empty()) {
        std::cerr << "警告: 未找到有效轮廓" << std::endl;
        return;
    }

    struct ContourInfo {
        int index;
        double diameter;
        size_t point_count;
    };

    std::vector<ContourInfo> infos;
    for (size_t i = 0; i < contours.size(); i++) {
        if (contours[i].size() < 5) continue;
        cv::RotatedRect ellipse = cv::fitEllipse(contours[i]);
        double dia = (ellipse.size.width + ellipse.size.height) / 2.0;
        infos.push_back({(int)i, dia, contours[i].size()});
    }

    if (infos.empty()) return;

    std::sort(infos.begin(), infos.end(),
              [](const auto& a, const auto& b) { return a.diameter > b.diameter; });

    double large_dia = infos.front().diameter;
    double small_dia = infos.back().diameter;

    std::vector<cv::Point> best_large, best_small;
    size_t best_large_pts = 0, best_small_pts = 0;

    for (const auto& info : infos) {
        if (std::abs(info.diameter - large_dia) < large_dia * 0.15) {
            if (info.point_count > best_large_pts) {
                best_large = contours[info.index];
                best_large_pts = info.point_count;
            }
        }
        if (std::abs(info.diameter - small_dia) < small_dia * 0.15) {
            if (info.point_count > best_small_pts) {
                best_small = contours[info.index];
                best_small_pts = info.point_count;
            }
        }
    }

    if (!best_large.empty() && !best_small.empty()) {
        if (large_dia > small_dia * 1.3) {
            outer_contour = best_large;
            inner_contour = best_small;
        } else {
            outer_contour = best_large;
        }
    } else if (!best_large.empty()) {
        outer_contour = best_large;
    }
}

std::vector<cv::Point2f> SubPixelMeasurement::subpixelRefine(
    const cv::Mat& gray, const std::vector<cv::Point>& contour)
{
    if (contour.size() < 10) {
        std::vector<cv::Point2f> result;
        for (const auto& p : contour) {
            result.push_back(cv::Point2f((float)p.x, (float)p.y));
        }
        return result;
    }

    std::vector<cv::Point> approx;
    double epsilon = 0.5;
    cv::approxPolyDP(contour, approx, epsilon, true);

    std::vector<cv::Point2f> corners_f;
    for (const auto& p : approx) {
        corners_f.push_back(cv::Point2f((float)p.x, (float)p.y));
    }

    cv::Size win_size(7, 7);
    cv::Size zero_zone(-1, -1);
    cv::TermCriteria criteria(cv::TermCriteria::EPS + cv::TermCriteria::COUNT, 30, 0.001);
    cv::cornerSubPix(gray, corners_f, win_size, zero_zone, criteria);

    return corners_f;
}

CircleMeasurement SubPixelMeasurement::measureCircle(
    const cv::Mat& gray,
    const std::vector<cv::Point>& contour,
    const std::string& label)
{
    CircleMeasurement result;

    if (contour.size() < 5) {
        std::cerr << "警告: " << label << " 轮廓点数不足，无法拟合" << std::endl;
        return result;
    }

    std::vector<cv::Point2f> refined = subpixelRefine(gray, contour);
    result.refined_points = refined;

    cv::RotatedRect ellipse;
    if (refined.size() >= 5) {
        ellipse = cv::fitEllipse(refined);
    } else {
        std::vector<cv::Point2f> contour_f;
        for (const auto& p : contour) {
            contour_f.push_back(cv::Point2f((float)p.x, (float)p.y));
        }
        ellipse = cv::fitEllipse(contour_f);
    }

    result.ellipse = ellipse;
    result.center = ellipse.center;

    float major = ellipse.size.width;
    float minor = ellipse.size.height;
    float avg_diameter_px = (major + minor) / 2.0f;
    result.radius_px = avg_diameter_px / 2.0f;
    result.radius_mm = result.radius_px * (float)mm_per_pixel_;
    result.diameter_mm = result.radius_mm * 2.0f;

    std::cout << "[" << label << "] 拟合椭圆:" << std::endl;
    std::cout << "  中心: (" << std::fixed << std::setprecision(2)
              << result.center.x << ", " << result.center.y << ")" << std::endl;
    std::cout << "  长轴: " << major << " px, 短轴: " << minor << " px" << std::endl;
    std::cout << "  平均直径(像素): " << avg_diameter_px << " px" << std::endl;
    std::cout << "  平均直径(物理): " << std::fixed << std::setprecision(3)
              << result.diameter_mm << " mm" << std::endl;

    return result;
}

static void drawCross(cv::Mat& image, cv::Point2f center, int size,
                      const cv::Scalar& color, int thickness = 1) {
    cv::line(image,
             cv::Point((int)(center.x - size), (int)center.y),
             cv::Point((int)(center.x + size), (int)center.y),
             color, thickness, cv::LINE_AA);
    cv::line(image,
             cv::Point((int)center.x, (int)(center.y - size)),
             cv::Point((int)center.x, (int)(center.y + size)),
             color, thickness, cv::LINE_AA);
}

void SubPixelMeasurement::drawResults(cv::Mat& image,
                                       const CircleMeasurement& outer,
                                       const CircleMeasurement& inner) {
    cv::Scalar green(0, 255, 0);
    cv::Scalar yellow(0, 255, 255);
    cv::Scalar white(255, 255, 255);
    int font = cv::FONT_HERSHEY_SIMPLEX;

    if (outer.radius_px > 0) {
        cv::ellipse(image, outer.ellipse, green, 2, cv::LINE_AA);
        cv::circle(image, outer.center, 4, green, -1, cv::LINE_AA);
        drawCross(image, outer.center, 10, green, 2);

        std::ostringstream oss;
        oss << "Outer Dia: " << std::fixed << std::setprecision(3) << outer.diameter_mm << " mm";
        cv::putText(image, oss.str(),
                    cv::Point((int)outer.center.x - 80, (int)outer.center.y - 30),
                    font, 0.6, yellow, 2, cv::LINE_AA);

        oss.str("");
        oss << "R=" << std::fixed << std::setprecision(1) << outer.radius_px << " px";
        cv::putText(image, oss.str(),
                    cv::Point((int)outer.center.x - 50, (int)outer.center.y + 10),
                    font, 0.5, white, 1, cv::LINE_AA);
    }

    if (inner.radius_px > 0) {
        cv::ellipse(image, inner.ellipse, green, 2, cv::LINE_AA);
        cv::circle(image, inner.center, 4, green, -1, cv::LINE_AA);
        drawCross(image, inner.center, 10, green, 2);

        std::ostringstream oss;
        oss << "Inner Dia: " << std::fixed << std::setprecision(3) << inner.diameter_mm << " mm";
        cv::putText(image, oss.str(),
                    cv::Point((int)inner.center.x - 80, (int)inner.center.y - 30),
                    font, 0.6, yellow, 2, cv::LINE_AA);

        oss.str("");
        oss << "R=" << std::fixed << std::setprecision(1) << inner.radius_px << " px";
        cv::putText(image, oss.str(),
                    cv::Point((int)inner.center.x - 50, (int)inner.center.y + 10),
                    font, 0.5, white, 1, cv::LINE_AA);
    }

    std::ostringstream calib;
    calib << "Calibration: " << std::fixed << std::setprecision(3) << mm_per_pixel_ << " mm/px";
    cv::putText(image, calib.str(), cv::Point(15, 30), font, 0.6, white, 1, cv::LINE_AA);

    cv::putText(image, "Sub-Pixel Measurement System",
                cv::Point(15, 55), font, 0.55, cv::Scalar(200, 200, 200), 1, cv::LINE_AA);
}

MeasurementResult SubPixelMeasurement::measure(const std::string& image_path) {
    MeasurementResult result;
    result.calibration_factor = mm_per_pixel_;

    cv::Mat src = cv::imread(image_path, cv::IMREAD_COLOR);
    if (src.empty()) {
        std::cerr << "错误: 无法读取图像 " << image_path << std::endl;
        return result;
    }

    std::cout << "图像尺寸: " << src.cols << " x " << src.rows << std::endl;
    std::cout << "标定系数: " << mm_per_pixel_ << " mm/pixel" << std::endl;

    cv::Mat gray, blurred, edges;
    preprocess(src, gray, blurred);
    detectEdges(blurred, edges);

    std::vector<std::vector<cv::Point>> contours;
    extractContours(edges, contours);

    std::cout << "检测到 " << contours.size() << " 个有效轮廓" << std::endl;

    std::vector<cv::Point> outer_contour, inner_contour;
    findGasketContours(contours, outer_contour, inner_contour);

    cv::Mat annotated = src.clone();

    if (!outer_contour.empty()) {
        result.outer_circle = measureCircle(gray, outer_contour, "外圆");
    }

    if (!inner_contour.empty()) {
        result.inner_circle = measureCircle(gray, inner_contour, "内孔");
    }

    drawResults(annotated, result.outer_circle, result.inner_circle);
    result.annotated_image = annotated;

    return result;
}

bool SubPixelMeasurement::saveAnnotatedImage(const std::string& output_path,
                                              const MeasurementResult& result) {
    if (result.annotated_image.empty()) {
        std::cerr << "错误: 标注图像为空，无法保存" << std::endl;
        return false;
    }
    return cv::imwrite(output_path, result.annotated_image);
}

void SubPixelMeasurement::printMeasurementReport(const MeasurementResult& result) const {
    std::cout << "\n";
    std::cout << "╔══════════════════════════════════════════════╗" << std::endl;
    std::cout << "║   亚像素高精度尺寸测量报告                    ║" << std::endl;
    std::cout << "╠══════════════════════════════════════════════╣" << std::endl;
    std::cout << "║ 标定系数: " << std::fixed << std::setprecision(3)
              << mm_per_pixel_ << " mm/pixel                     ║" << std::endl;
    std::cout << "╠══════════════════════════════════════════════╣" << std::endl;

    if (result.outer_circle.radius_px > 0) {
        std::cout << "║ 外圆测量:                                    ║" << std::endl;
        std::cout << "║   中心: (" << std::fixed << std::setprecision(2)
                  << result.outer_circle.center.x << ", "
                  << result.outer_circle.center.y << ") px                ║" << std::endl;
        std::cout << "║   直径: " << std::fixed << std::setprecision(3)
                  << result.outer_circle.diameter_mm << " mm                          ║" << std::endl;
        std::cout << "║   半径像素: " << std::fixed << std::setprecision(2)
                  << result.outer_circle.radius_px << " px                          ║" << std::endl;
    }

    if (result.inner_circle.radius_px > 0) {
        std::cout << "╠══════════════════════════════════════════════╣" << std::endl;
        std::cout << "║ 内孔测量:                                    ║" << std::endl;
        std::cout << "║   中心: (" << std::fixed << std::setprecision(2)
                  << result.inner_circle.center.x << ", "
                  << result.inner_circle.center.y << ") px                ║" << std::endl;
        std::cout << "║   直径: " << std::fixed << std::setprecision(3)
                  << result.inner_circle.diameter_mm << " mm                          ║" << std::endl;
        std::cout << "║   半径像素: " << std::fixed << std::setprecision(2)
                  << result.inner_circle.radius_px << " px                          ║" << std::endl;
    }

    std::cout << "╚══════════════════════════════════════════════╝" << std::endl;
    std::cout << std::endl;
}