CXX ?= c++
ARCH ?= -march=native
FLAGS = -std=c++20 -O3 $(ARCH) -pthread

all: bin/genielamp-fast bin/genielamp-max
bin/genielamp-fast: engine/engine.cpp engine/words.hpp engine/lamp.hpp
	mkdir -p bin && $(CXX) $(FLAGS) -DWIDE=128 -o $@ engine/engine.cpp
bin/genielamp-max: engine/engine.cpp engine/words.hpp engine/lamp.hpp
	mkdir -p bin && $(CXX) $(FLAGS) -DWIDE=512 -o $@ engine/engine.cpp

# For training: makes games, plays matches between networks. make bin/lamp WIDE=512 for networks of Max's size.
WIDE ?= 128
bin/lamp: engine/lamp.cpp engine/lamp.hpp
	mkdir -p bin && $(CXX) $(FLAGS) -DWIDE=$(WIDE) -o $@ engine/lamp.cpp
clean:
	rm -f bin/genielamp-fast bin/genielamp-max bin/lamp
.PHONY: all clean
