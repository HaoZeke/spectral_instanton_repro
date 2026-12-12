#include <Eigen/Dense>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

#include "gpr/linalg/CusolverEigh.h"

int main()
{
    gpr::linalg::CusolverEighLib::setVerbose(true);
    auto& gpu = gpr::linalg::CusolverEighLib::instance();
    std::printf("available=%d\n", gpu.available() ? 1 : 0);
    if (!gpu.available()) return 2;

    const std::vector<int> sizes = {512, 1024, 2048, 3072, 4096};
    for (int n : sizes) {
        Eigen::MatrixXd A = Eigen::MatrixXd::Zero(n, n);
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i <= j; ++i) {
                double v = std::exp(-0.002 * (i - j) * (i - j)) * 0.5;
                if (i == j) v += 5.0 + 0.001 * i;
                A(i, j) = v;
                A(j, i) = v;
            }
        }
        Eigen::VectorXd w_gpu, w_novec;
        Eigen::MatrixXd v_gpu, L_gpu;
        // Warmup GPU cached cuSOLVER handle & grow-only scratch pool
        if (!gpu.allEigenpairs(A, w_gpu, v_gpu)) return 3;

        auto t0 = std::chrono::steady_clock::now();
        if (!gpu.allEigenpairs(A, w_gpu, v_gpu)) return 3;
        const double t_eigh_gpu =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
                .count();

        t0 = std::chrono::steady_clock::now();
        if (!gpu.allEigenvalues(A, w_novec)) return 4;
        const double t_novec_gpu =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
                .count();

        t0 = std::chrono::steady_clock::now();
        if (!gpu.choleskyLower(A, L_gpu)) return 5;
        const double t_chol_gpu =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
                .count();

        t0 = std::chrono::steady_clock::now();
        Eigen::LLT<Eigen::MatrixXd> llt_cpu(A);
        const double t_chol_cpu =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
                .count();

        double t_eigh_cpu = 0.0;
        double max_eig_diff = 0.0;
        if (n <= 2048) {
            t0 = std::chrono::steady_clock::now();
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(A);
            t_eigh_cpu = std::chrono::duration<double>(
                             std::chrono::steady_clock::now() - t0)
                             .count();
            max_eig_diff = (w_gpu - es.eigenvalues()).cwiseAbs().maxCoeff();
        } else {
            max_eig_diff = (w_gpu - w_novec).cwiseAbs().maxCoeff();
        }
        const double max_chol_diff =
            (L_gpu - Eigen::MatrixXd(llt_cpu.matrixL())).cwiseAbs().maxCoeff();
        std::printf(
            "n=%d eigh_gpu=%.4f novec_gpu=%.4f eigh_cpu=%.4f chol_gpu=%.4f "
            "chol_cpu=%.4f eig_diff=%.3e chol_diff=%.3e scratch_mib=%.1f\n",
            n, t_eigh_gpu, t_novec_gpu, t_eigh_cpu, t_chol_gpu, t_chol_cpu,
            max_eig_diff, max_chol_diff,
            static_cast<double>(gpu.peakScratchBytes()) / (1024.0 * 1024.0));
    }
    return 0;
}
