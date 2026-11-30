# The starter: a reader for the data, and a program that prints a summary.
#   make && ./readdata ../data/k49_norm_10NN
CC      ?= gcc
CILK_CC ?= /opt/opencilk-3.0.0/bin/clang
CFLAGS  ?= -O3 -Wall -Wextra
MATIO_CFLAGS := $(shell pkg-config --cflags matio 2>/dev/null)
MATIO_LIBS   := $(shell pkg-config --libs matio 2>/dev/null || echo -lmatio)

TARGETS = readdata tsne_seq tsne_omp tsne_cilk tsne_pthread

all: $(TARGETS)

readdata: readdata.c data.c data.h
	$(CC) $(CFLAGS) $(MATIO_CFLAGS) -o $@ readdata.c data.c $(MATIO_LIBS)

tsne_seq: tsne_seq.c data.c data.h
	$(CC) $(CFLAGS) $(MATIO_CFLAGS) -o $@ tsne_seq.c data.c $(MATIO_LIBS) -lm

tsne_omp: tsne_omp.c data.c data.h
	$(CC) $(CFLAGS) -fopenmp $(MATIO_CFLAGS) -o $@ tsne_omp.c data.c $(MATIO_LIBS) -lm

tsne_cilk: tsne_cilk.c data.c data.h
	$(CILK_CC) $(CFLAGS) -fopencilk $(MATIO_CFLAGS) -o $@ tsne_cilk.c data.c $(MATIO_LIBS) -lm

tsne_pthread: tsne_pthread.c data.c data.h
	$(CC) $(CFLAGS) -pthread $(MATIO_CFLAGS) -o $@ tsne_pthread.c data.c $(MATIO_LIBS) -lm

clean:
	rm -f $(TARGETS)
.PHONY: all clean