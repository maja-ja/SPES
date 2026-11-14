CC = clang
CFLAGS = -O2 -Wall -Wextra

all: vm os.bin spes.bin

vm: vm.c
	$(CC) $(CFLAGS) -o vm vm.c

os.bin: os.spes asm.py
	python3 asm.py os.spes os.bin

spes.bin: spes.spes asm.py
	python3 asm.py spes.spes spes.bin

run: all
	./vm spes.bin

clean:
	rm -f vm os.bin spes.bin

.PHONY: all run clean
