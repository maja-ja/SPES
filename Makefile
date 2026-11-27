AS = clang

.PHONY: all run run-nn run-interp run-mb clean

all: build/nn build/interpreter build/interpreter_mb

build/nn: nn.s
	@mkdir -p build
	$(AS) -arch arm64 nn.s -o build/nn

build/interpreter: interpreter.s
	@mkdir -p build
	$(AS) -arch arm64 interpreter.s -o build/interpreter

build/interpreter_mb: interpreter_mb.s
	@mkdir -p build
	$(AS) -arch arm64 interpreter_mb.s -o build/interpreter_mb

run-nn: build/nn
	./build/nn

run-interp: build/interpreter
	./build/interpreter

run-mb: build/interpreter_mb
	./build/interpreter_mb

run: run-mb

clean:
	rm -rf build
