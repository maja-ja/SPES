AS = clang

.PHONY: all run test demo pipe chat run-nn run-interp run-mb run-moe clean

all: build/nn build/interpreter build/interpreter_mb build/moe_mt build/spes_tf build/spes_tf_moe build/libspes.a build/libspes.dylib build/libspes_qwen.a build/libspes_qwen.dylib build/libspes_q4.a build/libspes_q4.dylib build/libspes_hetero_q4.a build/libspes_hetero_q4.dylib build/libspes_moe.a build/libspes_moe.dylib build/libspes_hetero_moe.a build/libspes_hetero_moe.dylib

build/nn: nn.s
	@mkdir -p build
	$(AS) -arch arm64 nn.s -o build/nn

build/interpreter: interpreter.s
	@mkdir -p build
	$(AS) -arch arm64 interpreter.s -o build/interpreter

build/interpreter_mb: interpreter_mb.s
	@mkdir -p build
	$(AS) -arch arm64 interpreter_mb.s -o build/interpreter_mb

build/libspes_moe.o: spes_moe.s
	@mkdir -p build
	$(AS) -arch arm64 -c spes_moe.s -o build/libspes_moe.o

build/libspes_moe.a: build/libspes_moe.o
	ar rcs build/libspes_moe.a build/libspes_moe.o

build/libspes_moe.dylib: build/libspes_moe.o
	$(AS) -arch arm64 -dynamiclib -lpthread build/libspes_moe.o -o build/libspes_moe.dylib

build/moe_mt: moe_mt.s build/libspes_moe.a
	@mkdir -p build
	$(AS) -arch arm64 -lpthread moe_mt.s build/libspes_moe.a -o build/moe_mt

build/spes_tf: spes_tf.s
	@mkdir -p build
	$(AS) -arch arm64 -lpthread spes_tf.s -o build/spes_tf

build/spes_tf_moe: spes_tf_moe.s
	@mkdir -p build
	$(AS) -arch arm64 -march=armv8.2-a+dotprod -lpthread spes_tf_moe.s -o build/spes_tf_moe

build/libspes.o: spes_lib.s
	@mkdir -p build
	$(AS) -arch arm64 -march=armv8.2-a+dotprod -c spes_lib.s -o build/libspes.o

build/libspes.a: build/libspes.o
	ar rcs build/libspes.a build/libspes.o

build/libspes.dylib: build/libspes.o
	$(AS) -arch arm64 -dynamiclib -lpthread build/libspes.o -o build/libspes.dylib

build/libspes_qwen.o: spes_qwen.s
	@mkdir -p build
	$(AS) -arch arm64 -march=armv8.2-a+dotprod -c spes_qwen.s -o build/libspes_qwen.o

build/libspes_qwen.a: build/libspes_qwen.o
	ar rcs build/libspes_qwen.a build/libspes_qwen.o

build/libspes_qwen.dylib: build/libspes_qwen.o
	$(AS) -arch arm64 -dynamiclib -lpthread build/libspes_qwen.o -o build/libspes_qwen.dylib

build/libspes_q4.o: spes_q4.s
	@mkdir -p build
	$(AS) -arch arm64 -march=armv8.2-a+dotprod -c spes_q4.s -o build/libspes_q4.o

build/libspes_q4.a: build/libspes_q4.o
	ar rcs build/libspes_q4.a build/libspes_q4.o

build/libspes_q4.dylib: build/libspes_q4.o
	$(AS) -arch arm64 -dynamiclib -lpthread build/libspes_q4.o -o build/libspes_q4.dylib

build/libspes_hetero_q4.o: spes_hetero_q4.m include/spes.h
	@mkdir -p build
	$(AS) -O3 -Wall -Wextra -arch arm64 -march=armv8.2-a+dotprod -c spes_hetero_q4.m -o build/libspes_hetero_q4.o

build/libspes_hetero_q4.a: build/libspes_hetero_q4.o
	ar rcs build/libspes_hetero_q4.a build/libspes_hetero_q4.o

build/libspes_hetero_q4.dylib: build/libspes_hetero_q4.o
	$(AS) -arch arm64 -dynamiclib -framework Metal -framework Foundation -lpthread build/libspes_hetero_q4.o -o build/libspes_hetero_q4.dylib

build/libspes_hetero_moe.o: spes_hetero_moe.m include/spes.h
	@mkdir -p build
	$(AS) -O3 -Wall -Wextra -arch arm64 -c spes_hetero_moe.m -o build/libspes_hetero_moe.o

build/libspes_hetero_moe.a: build/libspes_hetero_moe.o
	ar rcs build/libspes_hetero_moe.a build/libspes_hetero_moe.o

build/libspes_hetero_moe.dylib: build/libspes_hetero_moe.o
	$(AS) -arch arm64 -dynamiclib -framework Metal -framework Foundation -lpthread build/libspes_hetero_moe.o -o build/libspes_hetero_moe.dylib

run-nn: build/nn
	./build/nn

run-interp: build/interpreter
	./build/interpreter

run-mb: build/interpreter_mb
	./build/interpreter_mb

run-moe: build/moe_mt
	./build/moe_mt

test: build/spes_tf build/spes_tf_moe
	python3 spes_ts.py

pipe: build/spes_tf_moe
	python3 spes_pipe.py

chat: build/spes_tf
	python3 spes_chat.py "Once upon a time, a little robot" 120

demo: build/libspes_qwen.a examples/c_demo.c
	$(AS) -O2 -arch arm64 examples/c_demo.c build/libspes_qwen.a -lpthread -lm -o build/c_demo
	./build/c_demo

metal: spes_metal.m
	@mkdir -p build
	$(AS) -O3 -arch arm64 -framework Metal -framework Foundation spes_metal.m -o build/spes_metal
	./build/spes_metal

hetero: spes_hetero.m
	@mkdir -p build
	$(AS) -O3 -arch arm64 -march=armv8.2-a+dotprod -framework Metal -framework Foundation -lpthread spes_hetero.m -o build/spes_hetero
	./build/spes_hetero

run: test

clean:
	rm -rf build
