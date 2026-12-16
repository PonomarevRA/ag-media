.PHONY: all
all: build/libnano.dylib

build/libnano.dylib: engine.m
	mkdir -p build
	$(CC) -O3 -Wall -fobjc-arc -dynamiclib -framework Foundation -framework Metal $< -o $@.tmp
	mv $@.tmp $@
