#pragma once

#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

struct CircleMeasurement {
    cv::Point2f center;
    float radius_px;
    float radius_mm;
    float diameter_mm;
    cv::RotatedRect ellipse;
    std::vector<cv::Point2f> refined_points;
};

struct MeasurementResult {
    CircleMeasurement outer_circle;
    CircleMeasurement inner_circle;
    double calibration_factor;
    cv::Mat annotated_image;
};

class SubPixelMeasurement {
public:
    SubPixelMeasurement(double mm_per_pixel = 0.05);

    void setCalibrationFactor(double mm_per_pixel);
    double getCalibrationFactor() const;

    void setCannyThresholds(double low, double high);
    void setGaussianKernelSize(int size);

    MeasurementResult measure(const std::string& image_path);

    bool saveAnnotatedImage(const std::string& output_path,
                            const MeasurementResult& result);

    void printMeasurementReport(const MeasurementResult& result) const;

private:
    void preprocess(const cv::Mat& src, cv::Mat& gray, cv::Mat& blurred);

    void detectEdges(const cv::Mat& blurred, cv::Mat& edges);

    void extractContours(const cv::Mat& edges,
                         std::vector<std::vector<cv::Point>>& contours);

    void findGasketContours(const std::vector<std::vector<cv::Point>>& contours,
                            std::vector<cv::Point>& outer_contour,
                            std::vector<cv::Point>& inner_contour);

    std::vector<cv::Point2f> subpixelRefine(const cv::Mat& gray,
                                             const std::vector<cv::Point>& contour);

    CircleMeasurement measureCircle(const cv::Mat& gray,
                                    const std::vector<cv::Point>& contour,
                                    const std::string& label);

    void drawResults(cv::Mat& image,
                     const CircleMeasurement& outer,
                     const CircleMeasurement& inner);

    double mm_per_pixel_;
    double canny_low_;
    double canny_high_;
    int gaussian_kernel_size_;
    double min_contour_area_;
};