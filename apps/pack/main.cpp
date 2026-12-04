#include "artifact/xinfer_pack.h"

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace {

void print_usage() {
    std::cout << "Usage: xinfer-pack <input.(ninfer|xinfer)> <output.xinfer> [options]\n"
              << "  --max-file-bytes <N>   Max shard size in bytes (default: 4000000000 / 4 GB)\n"
              << "  --preset <name>        Embed recommended Xinfer preset name\n"
              << "  --extra-arg <arg>      Append recommended launch flag (repeatable)\n"
              << "  --no-compress          Disable DirectStorage 1.4.0 Zstd chunk compression\n";
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        print_usage();
        return 1;
    }
    const std::filesystem::path input_path(argv[1]);
    const std::filesystem::path output_path(argv[2]);
    ninfer::artifact::XinferPackOptions opts;

    for (int i = 3; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            print_usage();
            return 0;
        } else if (arg == "--no-compress") {
            opts.compress = false;
        } else if (arg == "--max-file-bytes" && i + 1 < argc) {
            opts.max_file_bytes = std::stoull(argv[++i]);
        } else if (arg == "--preset" && i + 1 < argc) {
            opts.recommended_preset = argv[++i];
        } else if (arg == "--extra-arg" && i + 1 < argc) {
            opts.extra_args.emplace_back(argv[++i]);
        } else {
            std::cerr << "Unknown or incomplete argument: " << arg << "\n";
            return 1;
        }
    }

    try {
        const auto stats = ninfer::artifact::pack_xinfer(input_path, output_path, opts);
        const double pct =
            stats.logical_bytes > 0
                ? 100.0 * static_cast<double>(stats.physical_bytes) /
                      static_cast<double>(stats.logical_bytes)
                : 100.0;
        std::cout << "Packed " << output_path.string() << "\n"
                  << "  Logical payload : " << stats.logical_bytes << " B\n"
                  << "  Physical packed : " << stats.physical_bytes << " B (" << pct << "%)\n"
                  << "  DS14 Zstd chunks: " << stats.chunks_compressed << " / " << stats.chunks_total
                  << "\n"
                  << "  Output files    : " << stats.files_written << "\n"
                  << "  Preset metadata : " << stats.recommended_preset << "\n";
        return 0;
    } catch (const std::exception& err) {
        std::cerr << "xinfer-pack error: " << err.what() << "\n";
        return 1;
    }
}
