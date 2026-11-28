// Fast OpenFOAM volVectorField vorticity & cell-centre reader + PPM renderer.
// Zero external dependencies; compiles with: g++ -O3 -std=c++17 -fopenmp

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct Vec3 {
    double x = 0.0, y = 0.0, z = 0.0;
};

struct Rgb {
    uint8_t r, g, b;
};

// Strip OpenFOAM /* ... */ and // ... comments, tokenize stream up to internalField
bool read_foam_vector_field(const std::string& path, std::vector<Vec3>& out, bool& is_uniform, Vec3& uniform_val) {
    std::ifstream ifs(path);
    if (!ifs) {
        std::cerr << "Failed to open field file: " << path << "\n";
        return false;
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    const std::string text = ss.str();

    // Find "internalField" outside comments
    size_t pos = text.find("internalField");
    if (pos == std::string::npos) {
        std::cerr << "Could not find internalField in " << path << "\n";
        return false;
    }
    pos += 13;

    auto skip_ws = [&](size_t& p) {
        while (p < text.size()) {
            if (text[p] == '/' && p + 1 < text.size() && text[p + 1] == '/') {
                p += 2;
                while (p < text.size() && text[p] != '\n') ++p;
            } else if (text[p] == '/' && p + 1 < text.size() && text[p + 1] == '*') {
                p += 2;
                while (p + 1 < text.size() && !(text[p] == '*' && text[p + 1] == '/')) ++p;
                p += 2;
            } else if (std::isspace(static_cast<unsigned char>(text[p]))) {
                ++p;
            } else {
                break;
            }
        }
    };

    skip_ws(pos);
    if (text.compare(pos, 7, "uniform") == 0) {
        is_uniform = true;
        pos = text.find('(', pos);
        if (pos == std::string::npos) return false;
        ++pos;
        const char* start = text.c_str() + pos;
        char* end = nullptr;
        uniform_val.x = std::strtod(start, &end);
        uniform_val.y = std::strtod(end, &end);
        uniform_val.z = std::strtod(end, &end);
        return true;
    }

    is_uniform = false;
    // Expect: nonuniform List<vector> N ( (x y z) ... )
    size_t list_pos = text.find("List<vector>", pos);
    if (list_pos == std::string::npos) {
        std::cerr << "Expected List<vector> in " << path << "\n";
        return false;
    }
    pos = list_pos + 12;
    skip_ws(pos);
    char* end = nullptr;
    long count = std::strtol(text.c_str() + pos, &end, 10);
    if (count < 0) return false;
    pos = static_cast<size_t>(end - text.c_str());

    size_t open_paren = text.find('(', pos);
    if (open_paren == std::string::npos) return false;
    const char* cur = text.c_str() + open_paren + 1;
    const char* lim = text.c_str() + text.size();

    out.resize(static_cast<size_t>(count));
    for (long i = 0; i < count; ++i) {
        while (cur < lim && *cur != '(') ++cur;
        if (cur >= lim) {
            std::cerr << "Unexpected EOF reading vector " << i << " in " << path << "\n";
            return false;
        }
        ++cur;
        out[i].x = std::strtod(cur, &end);
        out[i].y = std::strtod(end, &end);
        out[i].z = std::strtod(end, &end);
        cur = end;
        while (cur < lim && *cur != ')') ++cur;
        if (cur < lim) ++cur;
    }
    return true;
}

Rgb sample_lut(const std::vector<std::array<double, 3>>& stops, double t) {
    t = std::clamp(t, 0.0, 1.0);
    double pos = t * static_cast<double>(stops.size() - 1);
    size_t idx = static_cast<size_t>(pos);
    if (idx >= stops.size() - 1) {
        const auto& s = stops.back();
        return {static_cast<uint8_t>(s[0] * 255.0 + 0.5),
                static_cast<uint8_t>(s[1] * 255.0 + 0.5),
                static_cast<uint8_t>(s[2] * 255.0 + 0.5)};
    }
    double f = pos - static_cast<double>(idx);
    const auto& a = stops[idx];
    const auto& b = stops[idx + 1];
    auto lerp = [&](int c) -> uint8_t {
        double v = a[c] + f * (b[c] - a[c]);
        return static_cast<uint8_t>(std::clamp(v, 0.0, 1.0) * 255.0 + 0.5);
    };
    return {lerp(0), lerp(1), lerp(2)};
}

Rgb map_color(const std::string& cmap, double t) {
    static const std::vector<std::array<double, 3>> inferno = {
        {0.001, 0.000, 0.014},
        {0.160, 0.043, 0.329},
        {0.471, 0.110, 0.427},
        {0.737, 0.216, 0.329},
        {0.929, 0.412, 0.145},
        {0.988, 0.698, 0.090},
        {0.988, 0.996, 0.643}
    };
    static const std::vector<std::array<double, 3>> plasma = {
        {0.050, 0.030, 0.528},
        {0.365, 0.004, 0.659},
        {0.659, 0.133, 0.588},
        {0.859, 0.361, 0.408},
        {0.969, 0.620, 0.231},
        {0.940, 0.975, 0.131}
    };
    static const std::vector<std::array<double, 3>> viridis = {
        {0.267, 0.005, 0.329},
        {0.283, 0.141, 0.458},
        {0.191, 0.407, 0.556},
        {0.128, 0.567, 0.551},
        {0.369, 0.789, 0.383},
        {0.993, 0.906, 0.144}
    };
    static const std::vector<std::array<double, 3>> coolwarm = {
        {0.230, 0.299, 0.754},
        {0.553, 0.690, 0.996},
        {0.865, 0.865, 0.865},
        {0.957, 0.604, 0.486},
        {0.706, 0.016, 0.150}
    };
    if (cmap == "plasma") return sample_lut(plasma, t);
    if (cmap == "viridis") return sample_lut(viridis, t);
    if (cmap == "coolwarm") return sample_lut(coolwarm, t);
    return sample_lut(inferno, t);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 25) {
        std::cerr << "Usage: render_vorticity <C> <vorticity> <out.ppm> "
                     "<nx> <ny> <nz> <xmin> <xmax> <ymin> <ymax> <zmin> <zmax> "
                     "<frame_w> <frame_h> <mode> <slice_z> <proj_z_min> <proj_z_max> "
                     "<component> <cmap> <vmax> <gamma> <out_w> <out_h> [overlay]\n";
        return 1;
    }

    const std::string c_path = argv[1];
    const std::string v_path = argv[2];
    const std::string out_path = argv[3];
    const int nx = std::stoi(argv[4]);
    const int ny = std::stoi(argv[5]);
    const int nz = std::stoi(argv[6]);
    const double xmin = std::stod(argv[7]);
    const double xmax = std::stod(argv[8]);
    const double ymin = std::stod(argv[9]);
    const double ymax = std::stod(argv[10]);
    const double zmin = std::stod(argv[11]);
    const double zmax = std::stod(argv[12]);
    const double frame_w = std::stod(argv[13]);
    const double frame_h = std::stod(argv[14]);
    const std::string mode = argv[15];
    const double slice_z = std::stod(argv[16]);
    const double proj_zmin = std::stod(argv[17]);
    const double proj_zmax = std::stod(argv[18]);
    const std::string comp = argv[19];
    const std::string cmap = argv[20];
    double vmax = std::stod(argv[21]);
    const double gamma = std::stod(argv[22]);
    const int out_w = std::stoi(argv[23]);
    const int out_h = std::stoi(argv[24]);
    const bool overlay = (argc >= 26) ? (std::stoi(argv[25]) != 0) : true;

    std::vector<Vec3> centres, vort;
    bool c_uni = false, v_uni = false;
    Vec3 c_uval, v_uval;
    if (!read_foam_vector_field(c_path, centres, c_uni, c_uval)) return 2;
    if (!read_foam_vector_field(v_path, vort, v_uni, v_uval)) return 3;

    const size_t total = static_cast<size_t>(nx) * ny * nz;
    std::vector<float> grid(total, 0.0f);
    std::vector<uint8_t> fluid(total, 0);

    const double dx = (xmax - xmin) / nx;
    const double dy = (ymax - ymin) / ny;
    const double dz = (zmax - zmin) / nz;

    const size_t n_cells = centres.size();
    for (size_t idx = 0; idx < n_cells; ++idx) {
        const Vec3& c = centres[idx];
        int ix = std::clamp(static_cast<int>((c.x - xmin) / dx), 0, nx - 1);
        int iy = std::clamp(static_cast<int>((c.y - ymin) / dy), 0, ny - 1);
        int iz = std::clamp(static_cast<int>((c.z - zmin) / dz), 0, nz - 1);
        const Vec3& w = v_uni ? v_uval : vort[idx];
        float val = 0.0f;
        if (comp == "z") {
            val = static_cast<float>(w.z);
        } else {
            val = static_cast<float>(std::sqrt(w.x * w.x + w.y * w.y + w.z * w.z));
        }
        size_t gidx = static_cast<size_t>(ix) + nx * (static_cast<size_t>(iy) + ny * static_cast<size_t>(iz));
        grid[gidx] = val;
        fluid[gidx] = 1;
    }

    // Identify obstacle cells inside z in [0, 1] by checking z ~ 0.5 layer
    int iz_obs = std::clamp(static_cast<int>((0.5 - zmin) / dz), 0, nz - 1);
    std::vector<uint8_t> solid2d(static_cast<size_t>(nx) * ny, 0);
    for (int iy = 0; iy < ny; ++iy) {
        for (int ix = 0; ix < nx; ++ix) {
            size_t gidx = static_cast<size_t>(ix) + nx * (static_cast<size_t>(iy) + ny * static_cast<size_t>(iz_obs));
            if (fluid[gidx] == 0) solid2d[static_cast<size_t>(ix) + nx * iy] = 1;
        }
    }

    // Reduce 3D grid -> 2D field on (nx, ny)
    std::vector<double> plane(static_cast<size_t>(nx) * ny, 0.0);
    if (mode == "slice") {
        double fz = (slice_z - zmin) / dz - 0.5;
        int iz0 = std::clamp(static_cast<int>(std::floor(fz)), 0, nz - 1);
        int iz1 = std::min(nz - 1, iz0 + 1);
        double tz = std::clamp(fz - iz0, 0.0, 1.0);
        for (int iy = 0; iy < ny; ++iy) {
            for (int ix = 0; ix < nx; ++ix) {
                size_t i0 = static_cast<size_t>(ix) + nx * (static_cast<size_t>(iy) + ny * static_cast<size_t>(iz0));
                size_t i1 = static_cast<size_t>(ix) + nx * (static_cast<size_t>(iy) + ny * static_cast<size_t>(iz1));
                plane[static_cast<size_t>(ix) + nx * iy] = (1.0 - tz) * grid[i0] + tz * grid[i1];
            }
        }
    } else {
        int iz_start = std::clamp(static_cast<int>((proj_zmin - zmin) / dz), 0, nz - 1);
        int iz_end = std::clamp(static_cast<int>((proj_zmax - zmin) / dz), 0, nz - 1);
        if (iz_end < iz_start) std::swap(iz_start, iz_end);
        int count_z = std::max(1, iz_end - iz_start + 1);
        for (int iy = 0; iy < ny; ++iy) {
            for (int ix = 0; ix < nx; ++ix) {
                double max_abs = 0.0;
                double signed_max = 0.0;
                double sum_sq = 0.0;
                double sum_val = 0.0;
                for (int iz = iz_start; iz <= iz_end; ++iz) {
                    size_t gidx = static_cast<size_t>(ix) + nx * (static_cast<size_t>(iy) + ny * static_cast<size_t>(iz));
                    double v = grid[gidx];
                    if (std::abs(v) > max_abs) {
                        max_abs = std::abs(v);
                        signed_max = v;
                    }
                    sum_sq += v * v;
                    sum_val += v;
                }
                if (comp == "z") {
                    double mean = sum_val / count_z;
                    plane[static_cast<size_t>(ix) + nx * iy] = 0.65 * signed_max + 0.35 * mean;
                } else {
                    double rms = std::sqrt(sum_sq / count_z);
                    plane[static_cast<size_t>(ix) + nx * iy] = 0.65 * max_abs + 0.35 * rms;
                }
            }
        }
    }

    if (vmax <= 0.0) {
        double pmax = 1e-6;
        for (double v : plane) pmax = std::max(pmax, std::abs(v));
        vmax = pmax;
    }

    // Crop to [-frame_w/2, frame_w/2] x [-frame_h/2, frame_h/2] with bilinear interpolation
    std::vector<uint8_t> rgb(static_cast<size_t>(out_w) * out_h * 3);
    const double half_fw = 0.5 * frame_w;
    const double half_fh = 0.5 * frame_h;

    auto sample_plane = [&](double x, double y) -> double {
        double fx = (x - xmin) / dx - 0.5;
        double fy = (y - ymin) / dy - 0.5;
        int ix0 = std::clamp(static_cast<int>(std::floor(fx)), 0, nx - 1);
        int iy0 = std::clamp(static_cast<int>(std::floor(fy)), 0, ny - 1);
        int ix1 = std::min(nx - 1, ix0 + 1);
        int iy1 = std::min(ny - 1, iy0 + 1);
        double tx = std::clamp(fx - ix0, 0.0, 1.0);
        double ty = std::clamp(fy - iy0, 0.0, 1.0);
        double v00 = plane[static_cast<size_t>(ix0) + nx * iy0];
        double v10 = plane[static_cast<size_t>(ix1) + nx * iy0];
        double v01 = plane[static_cast<size_t>(ix0) + nx * iy1];
        double v11 = plane[static_cast<size_t>(ix1) + nx * iy1];
        double v0 = v00 + tx * (v10 - v00);
        double v1 = v01 + tx * (v11 - v01);
        return v0 + ty * (v1 - v0);
    };

    auto is_edge = [&](double x, double y) -> bool {
        int ix = std::clamp(static_cast<int>((x - xmin) / dx), 0, nx - 1);
        int iy = std::clamp(static_cast<int>((y - ymin) / dy), 0, ny - 1);
        uint8_t s = solid2d[static_cast<size_t>(ix) + nx * iy];
        if (!s) return false;
        int xm = std::max(0, ix - 1), xp = std::min(nx - 1, ix + 1);
        int ym = std::max(0, iy - 1), yp = std::min(ny - 1, iy + 1);
        return !solid2d[static_cast<size_t>(xm) + nx * iy] ||
               !solid2d[static_cast<size_t>(xp) + nx * iy] ||
               !solid2d[static_cast<size_t>(ix) + nx * ym] ||
               !solid2d[static_cast<size_t>(ix) + nx * yp];
    };

    #pragma omp parallel for schedule(static)
    for (int py = 0; py < out_h; ++py) {
        // py=0 is top (+half_fh), py=out_h-1 is bottom (-half_fh)
        double y = half_fh - (py + 0.5) / out_h * frame_h;
        for (int px = 0; px < out_w; ++px) {
            double x = -half_fw + (px + 0.5) / out_w * frame_w;
            double v = sample_plane(x, y);
            double norm = 0.0;
            if (comp == "z") {
                double s = std::clamp(v / vmax, -1.0, 1.0);
                double mag = std::pow(std::abs(s), gamma);
                norm = 0.5 + 0.5 * (s >= 0.0 ? mag : -mag);
            } else {
                norm = std::pow(std::clamp(v / vmax, 0.0, 1.0), gamma);
            }
            Rgb c = map_color(cmap, norm);

            if (overlay && is_edge(x, y)) {
                c.r = static_cast<uint8_t>(0.55 * c.r + 0.45 * 240);
                c.g = static_cast<uint8_t>(0.55 * c.g + 0.45 * 245);
                c.b = static_cast<uint8_t>(0.55 * c.b + 0.45 * 255);
            }

            size_t off = (static_cast<size_t>(py) * out_w + px) * 3;
            rgb[off] = c.r;
            rgb[off + 1] = c.g;
            rgb[off + 2] = c.b;
        }
    }

    std::ofstream ofs(out_path, std::ios::binary);
    if (!ofs) {
        std::cerr << "Failed to write " << out_path << "\n";
        return 4;
    }
    ofs << "P6\n" << out_w << " " << out_h << "\n255\n";
    ofs.write(reinterpret_cast<const char*>(rgb.data()), static_cast<std::streamsize>(rgb.size()));
    return 0;
}
