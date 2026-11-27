AS = clang

.PHONY: all run run-nn run-interp clean

all: build/nn build/interpreter

build/nn: nn.s
	@mkdir -p build
	$(AS) -arch arm64 nn.s -o build/nn

build/interpreter: interpreter.s
	@mkdir -p build
	$(AS) -arch arm64 interpreter.s -o build/interpreter

run-nn: build/nn
	./build/nn

run-interp: build/interpreter
	./build/interpreter

run: run-interp

clean:
	rm -rf build
