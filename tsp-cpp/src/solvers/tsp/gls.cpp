#include <solver.h>
#include <factory.h>
#include <logger.h>
#include <random>
#include <chrono>
#include <exception>

namespace tsp {
    class GLS : public Solver { // NOLINT
    public:
        double time_limit = -1;
        size_t max_iter = 0;
        double lambda = 0.2;


        void Configure(const std::unordered_map<std::string, std::string> &opts) override {
            if (opts.contains("time")) {
                time_limit = std::stod(opts.at("time"));
            }
            if (opts.contains("max_iter")) {
                max_iter = std::stoull(opts.at("max_iter"));
            }
            if (opts.contains("lambda")) {
                lambda = std::stod(opts.at("lambda"));
            }
            if (max_iter <= 0 && time_limit <= 0) {
                throw std::invalid_argument("At least one of the parameters time or cnt_iter must be present");
            }
            app::Logger::GetInstance().AddDebug(
                    "gls configured: time_limit=" + std::to_string(time_limit) +
                    ", max_iter=" + std::to_string(max_iter) +
                    ", lambda=" + std::to_string(lambda));
        }

        void Solve(std::vector<int> &route) override {
            auto &logger = app::Logger::GetInstance();
            const Instance &inst = Instance::GetInstance();
            auto start = std::chrono::high_resolution_clock::now();
            logger.AddInfo("gls: start solve, n=" + std::to_string(inst.GetN()));

            auto nearest = tsp::SolverFactory::Create("nearest");
            nearest->Solve(route);
            const int n = inst.GetN();
            std::vector<std::vector<int>> penalties(n, std::vector<int>(n, 0));
            std::vector<int> best_route = route;
            double best_len = inst.RouteLength(best_route);

            // GLS penalties should be scaled to the instance.
            // Otherwise on large-distance instances penalties are too weak.
            const double penalty_coeff = lambda * (best_len / static_cast<double>(n));
            for (size_t iter_id = 0; (iter_id < max_iter || max_iter == 0) &&
                                     (ElapsedTime(start) < time_limit || time_limit <= 0); ++iter_id) {
                ImprovedTwoOpt(route, penalties, penalty_coeff, start);
                const double cur_len = inst.RouteLength(route);
                if (cur_len < best_len) {
                    best_route = route;
                    best_len = cur_len;
                    logger.AddDebug("gls: improved route_len=" + std::to_string(best_len) +
                                    ", iter=" + std::to_string(iter_id + 1));
                    logger.AddNewSolution("New", best_len);
                }

                double max_utility = -1.0;
                for (int i = 0; i < n; ++i) {
                    const int a = route[i];
                    const int b = route[i + 1];
                    double utility = inst.Distance(a, b) / (1.0 + static_cast<double>(penalties[a][b]));
                    max_utility = std::max(max_utility, utility);
                }
                double eps = 1e-8;
                for (int i = 0; i < n; ++i) {
                    const int a = route[i];
                    const int b = route[i + 1];
                    double utility = inst.Distance(a, b) / (1.0 + static_cast<double>(penalties[a][b]));
                    if (utility > max_utility - eps) {
                        ++penalties[a][b];
                        ++penalties[b][a];
                    }
                }
            }
            route = best_route;
            logger.AddInfo("gls: finish solve, route_len=" + std::to_string(inst.RouteLength(route)));
        }

    private:
        template<typename T>
        static double ElapsedTime(T start) {
            return static_cast<double>(std::chrono::duration_cast<std::chrono::seconds>(
                    std::chrono::high_resolution_clock::now() - start).count());
        }

        void ImprovedTwoOpt(std::vector<int> &route,
                            const std::vector<std::vector<int>> &penalties,
                            double penalty_coeff,
                            std::chrono::time_point<std::chrono::system_clock> start) const {
            const Instance &inst = Instance::GetInstance();
            int n = inst.GetN();
            bool found_improvement = true;
            auto improve_dist = [&penalties, &inst, penalty_coeff](int i, int j) {
                return inst.Distance(i, j) + penalty_coeff * static_cast<double>(penalties[i][j]);
            };
            while (found_improvement) {
                found_improvement = false;
                if (ElapsedTime(start) >= time_limit) {
                    break;
                }
                for (int i = 0; i < n - 1; ++i) {
                    for (int j = i + 2; j < n; ++j) {
                        if (i == 0 && j == n - 1) {
                            continue;
                        }
                        if (improve_dist(route[i], route[i + 1]) + improve_dist(route[j], route[j + 1]) >
                            improve_dist(route[i], route[j]) + improve_dist(route[i + 1], route[j + 1])) {
                            SwapPath(route, i + 1, j);
                            found_improvement = true;
                        }
                    }
                }
            }
        }

        static void SwapPath(std::vector<int> &route, int i, int j) {
            for (; i < j; i++, j--) {
                std::swap(route[i], route[j]);
            }
        }

    };

    static bool reg = (SolverFactory::RegisterSolver("gls", []() {
        return std::make_unique<GLS>();
    }), true);

}