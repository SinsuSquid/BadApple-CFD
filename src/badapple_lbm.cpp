// High-speed 2D D2Q9 TRT + Smagorinsky LES Lattice Boltzmann CFD solver & vorticity renderer
// for BadApple.mp4.
//
// Reads raw 8-bit grayscale frames (w_in x h_in) from stdin, embeds them in a padded 2D
// wind tunnel with smooth temporal Noble-Torczynski partial bounce-back obstacles, evolves
// continuous in-plane flow, and writes raw RGB24 frames (w_out x h_out) to stdout.
//
// Compile: g++ -O3 -march=native -std=c++17 -fopenmp src/badapple_lbm.cpp -o build/badapple_lbm

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {

// D2Q9 lattice constants
constexpr int Q = 9;
constexpr int CX[Q] = {0, 1, 0, -1, 0, 1, -1, -1, 1};
constexpr int CY[Q] = {0, 0, 1, 0, -1, 1, 1, -1, -1};
constexpr int OPP[Q] = {0, 3, 4, 1, 2, 7, 8, 5, 6};
constexpr double W[Q] = {
    4.0 / 9.0,
    1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0,
    1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0
};

struct Config {
    int in_w = 480;
    int in_h = 360;
    int pad_left = 64;
    int pad_right = 80;
    int pad_y = 64;
    int out_scale = 2;      // 2 -> 960x720
    int substeps = 18;      // LBM steps per video frame
    double tau = 0.518;     // Base relaxation time -> Re ~ 1500..2500
    double smag_c = 0.16;   // Smagorinsky turbulence constant for high-Re stability
    double u_wind = 0.085;  // In-plane +x wind speed (lattice units)
    double v_wind = 0.0;    // In-plane y wind component
    double vort_scale = 0.030;
    double gamma = 0.60;
    double black_thresh = 128.0;
    std::string cmap = "icefire";  // "icefire" (signed) or "inferno" (|omega|)
    bool draw_silhouette = true;
    int max_frames = -1;    // -1 = until EOF
};

struct Rgb {
    uint8_t r, g, b;
};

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
    auto ch = [&](int k) -> uint8_t {
        double v = a[k] + f * (b[k] - a[k]);
        return static_cast<uint8_t>(std::clamp(v, 0.0, 1.0) * 255.0 + 0.5);
    };
    return {ch(0), ch(1), ch(2)};
}

Rgb map_icefire(double s) {
    // s in [-1, 1]: cyan/blue (CCW) <- midnight dark (0) -> orange/amber/gold (CW)
    static const std::vector<std::array<double, 3>> stops = {
        {0.62, 0.96, 1.00},  // -1.0 bright ice cyan
        {0.10, 0.68, 0.98},  // -0.65 electric cyan-blue
        {0.04, 0.24, 0.55},  // -0.30 deep cobalt
        {0.03, 0.03, 0.07},  //  0.00 midnight background
        {0.48, 0.08, 0.16},  // +0.30 deep crimson
        {0.96, 0.36, 0.06},  // +0.65 vivid fiery orange
        {1.00, 0.93, 0.55},  // +1.00 incandescent gold
    };
    return sample_lut(stops, 0.5 * (std::clamp(s, -1.0, 1.0) + 1.0));
}

Rgb map_inferno(double t) {
    static const std::vector<std::array<double, 3>> stops = {
        {0.015, 0.010, 0.030},
        {0.160, 0.043, 0.329},
        {0.471, 0.110, 0.427},
        {0.737, 0.216, 0.329},
        {0.929, 0.412, 0.145},
        {0.988, 0.698, 0.090},
        {0.988, 0.996, 0.643}
    };
    return sample_lut(stops, t);
}

inline void compute_feq(double rho, double ux, double uy, double feq[Q]) {
    const double u2 = ux * ux + uy * uy;
    const double base = 1.0 - 1.5 * u2;
    for (int q = 0; q < Q; ++q) {
        const double cu = CX[q] * ux + CY[q] * uy;
        feq[q] = W[q] * rho * (base + 3.0 * cu + 4.5 * cu * cu);
    }
}

void parse_args(int argc, char** argv, Config& cfg) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next_d = [&]() -> double { return (i + 1 < argc) ? std::stod(argv[++i]) : 0.0; };
        auto next_i = [&]() -> int { return (i + 1 < argc) ? std::stoi(argv[++i]) : 0; };
        if (a == "--in-w") cfg.in_w = next_i();
        else if (a == "--in-h") cfg.in_h = next_i();
        else if (a == "--scale") cfg.out_scale = next_i();
        else if (a == "--substeps") cfg.substeps = next_i();
        else if (a == "--tau") cfg.tau = next_d();
        else if (a == "--u-wind") cfg.u_wind = next_d();
        else if (a == "--v-wind") cfg.v_wind = next_d();
        else if (a == "--vort-scale") cfg.vort_scale = next_d();
        else if (a == "--gamma") cfg.gamma = next_d();
        else if (a == "--cmap" && i + 1 < argc) cfg.cmap = argv[++i];
        else if (a == "--no-silhouette") cfg.draw_silhouette = false;
        else if (a == "--max-frames") cfg.max_frames = next_i();
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::ios::sync_with_stdio(false);
    Config cfg;
    parse_args(argc, argv, cfg);

    const int nx = cfg.pad_left + cfg.in_w + cfg.pad_right;
    const int ny = cfg.pad_y + cfg.in_h + cfg.pad_y;
    const size_t ncells = static_cast<size_t>(nx) * ny;

    // SoA layout for cache-friendly vectorization: f[q * ncells + idx]
    std::vector<float> f0(Q * ncells);
    std::vector<float> f1(Q * ncells);
    std::vector<float> ux_arr(ncells, static_cast<float>(cfg.u_wind));
    std::vector<float> uy_arr(ncells, static_cast<float>(cfg.v_wind));
    std::vector<float> rho_arr(ncells, 1.0f);
    std::vector<float> mask_prev(ncells, 0.0f);
    std::vector<float> mask_curr(ncells, 0.0f);
    std::vector<float> vort_arr(ncells, 0.0f);

    // Initialize equilibrium wind everywhere
    {
        double feq[Q];
        compute_feq(1.0, cfg.u_wind, cfg.v_wind, feq);
        for (int q = 0; q < Q; ++q) {
            std::fill(f0.begin() + q * ncells, f0.begin() + (q + 1) * ncells, static_cast<float>(feq[q]));
        }
    }

    const size_t frame_bytes = static_cast<size_t>(cfg.in_w) * cfg.in_h;
    std::vector<uint8_t> raw_in(frame_bytes);

    const int out_w = cfg.in_w * cfg.out_scale;
    const int out_h = cfg.in_h * cfg.out_scale;
    std::vector<uint8_t> rgb_out(static_cast<size_t>(out_w) * out_h * 3);

    double feq_inlet[Q];
    compute_feq(1.0, cfg.u_wind, cfg.v_wind, feq_inlet);

    const double smag_factor = 18.0 * cfg.smag_c * cfg.smag_c;  // 18 * C_s^2

    int frame_idx = 0;
    while (cfg.max_frames < 0 || frame_idx < cfg.max_frames) {
        size_t got = std::fread(raw_in.data(), 1, frame_bytes, stdin);
        if (got < frame_bytes) break;

        // Load frame mask into padded tunnel (0 = white/fluid, 1 = black/solid)
        std::fill(mask_curr.begin(), mask_curr.end(), 0.0f);
        for (int py = 0; py < cfg.in_h; ++py) {
            const int gy = cfg.pad_y + py;
            const size_t in_row = static_cast<size_t>(py) * cfg.in_w;
            const size_t g_row = static_cast<size_t>(gy) * nx + cfg.pad_left;
            for (int px = 0; px < cfg.in_w; ++px) {
                // Smooth soft edge near threshold avoids stair-step aliasing
                double lum = static_cast<double>(raw_in[in_row + px]);
                double solid = std::clamp((cfg.black_thresh + 24.0 - lum) / 48.0, 0.0, 1.0);
                mask_curr[g_row + px] = static_cast<float>(solid);
            }
        }
        if (frame_idx == 0) {
            mask_prev = mask_curr;
        }

        // Evolve N substeps with smooth temporal obstacle morphing
        for (int sub = 0; sub < cfg.substeps; ++sub) {
            const float alpha = (static_cast<float>(sub) + 0.5f) / static_cast<float>(cfg.substeps);

            #pragma omp parallel for schedule(static)
            for (int y = 0; y < ny; ++y) {
                for (int x = 0; x < nx; ++x) {
                    const size_t idx = static_cast<size_t>(y) * nx + x;
                    double f_loc[Q];
                    for (int q = 0; q < Q; ++q) {
                        f_loc[q] = f0[q * ncells + idx];
                    }

                    // Inlet (x == 0): Zou-He / equilibrium inflow
                    if (x == 0) {
                        for (int q = 0; q < Q; ++q) f_loc[q] = feq_inlet[q];
                    } else if (x == nx - 1) {
                        // Zero-gradient convective outflow copy from x - 1
                        const size_t src = idx - 1;
                        for (int q = 0; q < Q; ++q) f_loc[q] = f0[q * ncells + src];
                    }

                    double rho = f_loc[0] + f_loc[1] + f_loc[2] + f_loc[3] + f_loc[4] +
                                 f_loc[5] + f_loc[6] + f_loc[7] + f_loc[8];
                    rho = std::clamp(rho, 0.5, 1.6);
                    const double inv_rho = 1.0 / rho;
                    double ux = ((f_loc[1] + f_loc[5] + f_loc[8]) - (f_loc[3] + f_loc[6] + f_loc[7])) * inv_rho;
                    double uy = ((f_loc[2] + f_loc[5] + f_loc[6]) - (f_loc[4] + f_loc[7] + f_loc[8])) * inv_rho;

                    // Clamp velocity below Mach limit for rock-solid LBM stability on sudden silhouettes
                    const double u2 = ux * ux + uy * uy;
                    if (u2 > 0.0625) {  // |u| > 0.25
                        const double scale = 0.25 / std::sqrt(u2);
                        ux *= scale;
                        uy *= scale;
                    }

                    double feq[Q];
                    compute_feq(rho, ux, uy, feq);

                    // Smagorinsky LES local relaxation time
                    double qxx = 0.0, qxy = 0.0, qyy = 0.0;
                    for (int q = 1; q < Q; ++q) {
                        const double fneq = f_loc[q] - feq[q];
                        qxx += CX[q] * CX[q] * fneq;
                        qxy += CX[q] * CY[q] * fneq;
                        qyy += CY[q] * CY[q] * fneq;
                    }
                    const double pi_mag = std::sqrt(qxx * qxx + 2.0 * qxy * qxy + qyy * qyy);
                    const double tau_eff = 0.5 * (cfg.tau + std::sqrt(cfg.tau * cfg.tau + smag_factor * pi_mag * inv_rho));
                    const double omega_plus = 1.0 / tau_eff;
                    // TRT magic parameter Lambda = 1/4
                    const double tau_minus = 0.5 + 0.25 / std::max(1e-4, tau_eff - 0.5);
                    const double omega_minus = 1.0 / tau_minus;

                    // Smooth solid fraction B in [0, 1]
                    const double B = (1.0 - alpha) * mask_prev[idx] + alpha * mask_curr[idx];
                    const double Bw = (B > 1e-4)
                        ? (B * (tau_eff - 0.5)) / ((1.0 - B) + (tau_eff - 0.5))
                        : 0.0;

                    double f_post[Q];
                    f_post[0] = f_loc[0] - (1.0 - Bw) * omega_plus * (f_loc[0] - feq[0]);
                    for (int q = 1; q < Q; ++q) {
                        const int qo = OPP[q];
                        const double f_plus = 0.5 * (f_loc[q] + f_loc[qo]);
                        const double f_minus = 0.5 * (f_loc[q] - f_loc[qo]);
                        const double feq_plus = 0.5 * (feq[q] + feq[qo]);
                        const double feq_minus = 0.5 * (feq[q] - feq[qo]);
                        const double trt_col = -omega_plus * (f_plus - feq_plus) - omega_minus * (f_minus - feq_minus);
                        const double nt_col = f_loc[qo] - f_loc[q];  // Exact Noble-Torczynski for u_s = 0
                        f_post[q] = f_loc[q] + (1.0 - Bw) * trt_col + Bw * nt_col;
                    }

                    // Macroscopic velocity (damped inside solid for clean vorticity)
                    rho_arr[idx] = static_cast<float>(rho);
                    ux_arr[idx] = static_cast<float>(ux * (1.0 - Bw));
                    uy_arr[idx] = static_cast<float>(uy * (1.0 - Bw));

                    // Stream to neighbors (free-slip top/bottom, open boundaries at x=0 / x=nx-1)
                    for (int q = 0; q < Q; ++q) {
                        const int xn = x + CX[q];
                        if (xn < 0 || xn >= nx) continue;
                        int yn = y + CY[q];
                        int q_dest = q;
                        if (yn < 0) {
                            yn = 0;
                            // Free-slip specular reflection at bottom wall (flip y-component)
                            if (q == 4) q_dest = 2;
                            else if (q == 7) q_dest = 6;
                            else if (q == 8) q_dest = 5;
                        } else if (yn >= ny) {
                            yn = ny - 1;
                            // Free-slip specular reflection at top wall (flip y-component)
                            if (q == 2) q_dest = 4;
                            else if (q == 5) q_dest = 8;
                            else if (q == 6) q_dest = 7;
                        }
                        f1[q_dest * ncells + static_cast<size_t>(yn) * nx + xn] = static_cast<float>(f_post[q]);
                    }
                }
            }
            std::swap(f0, f1);
        }

        // Compute vorticity omega_z = duy/dx - dux/dy
        #pragma omp parallel for schedule(static)
        for (int y = 1; y < ny - 1; ++y) {
            const int ym = y - 1;
            const int yp = y + 1;
            for (int x = 1; x < nx - 1; ++x) {
                const size_t idx = static_cast<size_t>(y) * nx + x;
                const double duy_dx = 0.5 * (uy_arr[idx + 1] - uy_arr[idx - 1]);
                const double dux_dy = 0.5 * (ux_arr[static_cast<size_t>(yp) * nx + x] -
                                             ux_arr[static_cast<size_t>(ym) * nx + x]);
                vort_arr[idx] = static_cast<float>(duy_dx - dux_dy);
            }
        }

        // Render cropped viewport [pad_left .. pad_left+in_w) x [pad_y .. pad_y+in_h)
        // with bilinear sampling of vorticity + crisp solid silhouette rendering.
        #pragma omp parallel for schedule(static)
        for (int oy = 0; oy < out_h; ++oy) {
            const double fy = cfg.pad_y + (oy + 0.5) / cfg.out_scale - 0.5;
            const int y0 = std::clamp(static_cast<int>(std::floor(fy)), 0, ny - 1);
            const int y1 = std::min(ny - 1, y0 + 1);
            const double ty = std::clamp(fy - y0, 0.0, 1.0);

            for (int ox = 0; ox < out_w; ++ox) {
                const double fx = cfg.pad_left + (ox + 0.5) / cfg.out_scale - 0.5;
                const int x0 = std::clamp(static_cast<int>(std::floor(fx)), 0, nx - 1);
                const int x1 = std::min(nx - 1, x0 + 1);
                const double tx = std::clamp(fx - x0, 0.0, 1.0);

                auto bilerp = [&](const std::vector<float>& arr) -> double {
                    double v00 = arr[static_cast<size_t>(y0) * nx + x0];
                    double v10 = arr[static_cast<size_t>(y0) * nx + x1];
                    double v01 = arr[static_cast<size_t>(y1) * nx + x0];
                    double v11 = arr[static_cast<size_t>(y1) * nx + x1];
                    return (v00 + tx * (v10 - v00)) * (1.0 - ty) +
                           (v01 + tx * (v11 - v01)) * ty;
                };

                const double w = bilerp(vort_arr);
                const double s = std::clamp(w / cfg.vort_scale, -1.0, 1.0);
                const double mag = std::pow(std::abs(s), cfg.gamma);

                Rgb col = (cfg.cmap == "inferno")
                    ? map_inferno(mag)
                    : map_icefire(s >= 0.0 ? mag : -mag);

                if (cfg.draw_silhouette) {
                    const int px = std::clamp(ox / cfg.out_scale, 0, cfg.in_w - 1);
                    const int py = std::clamp(oy / cfg.out_scale, 0, cfg.in_h - 1);
                    const double solid_val = 1.0 - raw_in[static_cast<size_t>(py) * cfg.in_w + px] / 255.0;
                    // Inside solid: sleek obsidian silhouette (0.12x background + deep tint)
                    // Boundary pixels get a subtle crisp rim
                    const double mask_smooth = bilerp(mask_curr);
                    if (solid_val > 0.5) {
                        col.r = static_cast<uint8_t>(col.r * 0.14 + 6);
                        col.g = static_cast<uint8_t>(col.g * 0.14 + 6);
                        col.b = static_cast<uint8_t>(col.b * 0.16 + 10);
                    } else if (mask_smooth > 0.18 && mask_smooth < 0.72) {
                        col.r = static_cast<uint8_t>(std::min(255.0, col.r * 0.65 + 75.0));
                        col.g = static_cast<uint8_t>(std::min(255.0, col.g * 0.65 + 85.0));
                        col.b = static_cast<uint8_t>(std::min(255.0, col.b * 0.65 + 100.0));
                    }
                }

                const size_t off = (static_cast<size_t>(oy) * out_w + ox) * 3;
                rgb_out[off] = col.r;
                rgb_out[off + 1] = col.g;
                rgb_out[off + 2] = col.b;
            }
        }

        std::fwrite(rgb_out.data(), 1, rgb_out.size(), stdout);
        mask_prev.swap(mask_curr);
        ++frame_idx;

        if (frame_idx % 100 == 0) {
            std::cerr << "[badapple_lbm] solved & rendered frame " << frame_idx << "\n";
        }
    }

    std::cerr << "[badapple_lbm] finished " << frame_idx << " frames.\n";
    return 0;
}
