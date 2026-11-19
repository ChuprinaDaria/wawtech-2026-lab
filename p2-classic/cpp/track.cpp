// Classic vision in C++: the same three steps as track.py, and the same output, line for line.
//   pick the pixels of one colour, wipe away the specks, take the centre of what is left.
#include <chrono>
#include <cstdio>

#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: track <video file>\n");
        return 2;
    }
    cv::VideoCapture cap(argv[1]);
    if (!cap.isOpened()) {
        std::fprintf(stderr, "cannot open %s\n", argv[1]);
        return 1;
    }

    // Orange in HSV: hue (0..179 in OpenCV), saturation, value. The same numbers as in track.py.
    const cv::Scalar low(5, 120, 150), high(30, 255, 255);
    const double min_area = 30;  // fewer pixels than this is a speck, not the object
    const cv::Mat kernel = cv::Mat::ones(3, 3, CV_8U);

    cv::Mat frame, hsv, mask;
    int n = 0, found = 0;
    double spent_ms = 0;
    while (cap.read(frame)) {
        const auto start = std::chrono::steady_clock::now();
        cv::cvtColor(frame, hsv, cv::COLOR_BGR2HSV);
        cv::inRange(hsv, low, high, mask);
        cv::morphologyEx(mask, mask, cv::MORPH_OPEN, kernel);  // single stray pixels go away
        const cv::Moments m = cv::moments(mask, true);
        spent_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();

        if (m.m00 < min_area) {
            std::printf("%d - -\n", n);
        } else {
            std::printf("%d %.1f %.1f\n", n, m.m10 / m.m00, m.m01 / m.m00);
            ++found;
        }
        ++n;
    }
    // Timing goes to the other stream, so that the coordinates can be compared line by line.
    std::fprintf(stderr, "%d frames, found in %d, %.2f ms per frame\n", n, found, n ? spent_ms / n : 0.0);
    return 0;
}
