CC = clang
CFLAGS = -O2 -Wall -Wextra

all: vm os.bin spes.bin chem.bin protocell.bin genetics.bin dual_vm_demo.bin music.bin

vm: vm.c
	$(CC) $(CFLAGS) -o vm vm.c

os.bin: os.spes asm.py
	python3 asm.py os.spes os.bin

spes.bin: spes.spes asm.py
	python3 asm.py spes.spes spes.bin

chem.bin: chem.spes asm.py
	python3 asm.py chem.spes chem.bin

protocell.bin: protocell.spes asm.py
	python3 asm.py protocell.spes protocell.bin

genetics.bin: genetics.spes asm.py
	python3 asm.py genetics.spes genetics.bin

dual_vm_demo.bin: dual_vm_demo.spes asm.py
	python3 asm.py dual_vm_demo.spes dual_vm_demo.bin

music.bin: music.spes asm.py
	python3 asm.py music.spes music.bin

music.wav: vm music.bin
	./vm music.bin > music.wav

play-music: music.wav
	afplay music.wav

player: music.wav spes_daw.html
	swiftc -swift-version 5 -O -framework AppKit -framework WebKit -framework AVFoundation -o "SPES Music.app/Contents/MacOS/SPESMusic" music_player.swift
	open "SPES Music.app"

run: all
	./vm spes.bin

clean:
	rm -f vm os.bin spes.bin chem.bin protocell.bin genetics.bin dual_vm_demo.bin music.bin music.wav

.PHONY: all run clean play-music player
