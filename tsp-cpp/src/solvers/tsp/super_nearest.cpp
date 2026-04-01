#include <solver.h>
#include <factory.h>
#include <logger.h>
#include <random>
#include <algorithm>

namespace tsp {

    class SuperNearest : public Solver {
    public:
        void Configure(const std::unordered_map<std::string, std::string> &opts) override {

        }

        void Solve(std::vector<int> &route) override {
            auto &logger = app::Logger::GetInstance();
            const Instance &inst = Instance::GetInstance();
            int n = inst.GetN();
            logger.AddInfo("nearest: start solve, n=" + std::to_string(n));

            double best_len = std::numeric_limits<double>::max();

            for (int start = 0; start < n; start++) {
                std::vector<int> new_route = route;
                auto nearest = tsp::SolverFactory::Create("nearest");
                auto opts = std::unordered_map<std::string, std::string>();
                opts["start"] = std::to_string(start);
                nearest->Configure(opts);

                nearest->Solve(new_route);

                double len = inst.RouteLength(new_route);

                if (len < best_len) {
                    best_len = len;
                    route = new_route;
                }
            }
        }
    };

    // registration
    static bool reg = (SolverFactory::RegisterSolver("super_nearest", []() {
        return std::make_unique<SuperNearest>();
    }), true);

} // namespace tsp
