CXX      := g++-11
CXXFLAGS := -O3 -DNDEBUG -march=native -std=c++17 -pthread -Wall -Wextra
BIN      := bin
HNSWLIB  := third_party/hnswlib

SRC_HEADERS  := $(wildcard src/*.h) $(wildcard src/bench/*.h)
HNSW_HEADERS := $(wildcard $(HNSWLIB)/hnswlib/*.h)
HDR_DEPS     := $(SRC_HEADERS) $(HNSW_HEADERS)
BENCH_SRCS   := src/hnsw_bench.cpp $(wildcard src/bench/*.cpp)

TARGETS := $(BIN)/v0 $(BIN)/interleave

all: $(TARGETS)

$(BIN)/interleave: $(BENCH_SRCS) $(HDR_DEPS) | $(BIN)
	$(CXX) $(CXXFLAGS) -Isrc -isystem $(HNSWLIB) -o $@ $(BENCH_SRCS)

$(BIN)/v0: $(BENCH_SRCS) $(HDR_DEPS) | $(BIN)
	$(CXX) $(CXXFLAGS) -DHNSW_SEG_LEVEL0 -Isrc -isystem $(HNSWLIB) -o $@ $(BENCH_SRCS)

$(BIN):
	mkdir -p $(BIN)

clean:
	rm -rf $(BIN)

.PHONY: all clean
