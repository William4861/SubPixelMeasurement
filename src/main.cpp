#include "SubPixelMeasurement.h"
#include <iostream>
#include <string>

int main(int argc, char* argv[]) {
    std::string input_image = "gasket_test.png";
    std::string output_image = "gasket_measured.png";

    if (argc >= 2) {
        input_image = argv[1];
    }
    if (argc >= 3) {
        output_image = argv[2];
    }

    SubPixelMeasurement measurer(0.05);
    measurer.setCannyThresholds(40.0, 120.0);
    measurer.setGaussianKernelSize(5);

    std::cout << "╔═══════════════════════════════════════╗" << std::endl;
    std::cout << "║  基于 OpenCV 的高精度亚像素尺寸测量  ║" << std::endl;
    std::cout << "║  Sub-Pixel Precision Measurement      ║" << std::endl;
    std::cout << "╚═══════════════════════════════════════╝" << std::endl;
    std::cout << std::endl;
    std::cout << "输入图像: " << input_image << std::endl;
    std::cout << "输出图像: " << output_image << std::endl;
    std::cout << std::endl;

    MeasurementResult result = measurer.measure(input_image);

    if (result.annotated_image.empty()) {
        std::cerr << "测量失败，程序退出。" << std::endl;
        return -1;
    }

    measurer.printMeasurementReport(result);

    if (measurer.saveAnnotatedImage(output_image, result)) {
        std::cout << "标注图像已保存至: " << output_image << std::endl;
    } else {
        std::cerr << "保存标注图像失败。" << std::endl;
    }

    cv::namedWindow("Sub-Pixel Measurement", cv::WINDOW_NORMAL);
    cv::imshow("Sub-Pixel Measurement", result.annotated_image);
    std::cout << "按任意键关闭窗口..." << std::endl;
    cv::waitKey(0);
    cv::destroyAllWindows();

    return 0;
}