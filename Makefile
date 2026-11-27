AS = clang
TARGET = build/nn

.PHONY: all run clean

all: $(TARGET)

$(TARGET): nn.s
	@mkdir -p build
	$(AS) -arch arm64 nn.s -o $(TARGET)

run: $(TARGET)
	./$(TARGET)

clean:
	rm -rf build
