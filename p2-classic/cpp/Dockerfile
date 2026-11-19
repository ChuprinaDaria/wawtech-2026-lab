# Builds the C++ tracker inside a container, so that nobody has to install OpenCV for C++ by hand.
#   docker build -t lab-track p2-classic/cpp
#   docker run --rm -v "$PWD/data:/data:ro" lab-track /data/ball.mp4
FROM debian:bookworm-slim
RUN apt-get update \
    && apt-get install -y --no-install-recommends g++ cmake make libopencv-dev \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY CMakeLists.txt track.cpp ./
RUN cmake -S . -B build && cmake --build build
ENTRYPOINT ["/src/build/track"]
