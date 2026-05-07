NVCC = nvcc
CFLAGS = -O3 -std=c++11
TARGET = prefix_benchmark

all: $(TARGET)

$(TARGET): main.cu
	$(NVCC) $(CFLAGS) $< -o $@

clean:
	rm -f $(TARGET)
