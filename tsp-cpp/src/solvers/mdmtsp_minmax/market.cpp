#include "solver.h"
#include "factory.h"
#include <logger.h>

#include <algorithm>
#include <random>
#include <chrono>
#include <vector>
#include <map>
#include <iostream>

namespace mdmtsp_minmax {

    using CacheKey = std::vector<int>;
    using CacheValue = std::pair<std::vector<int>, double>;
    using TSPCache = std::map<CacheKey, CacheValue>;

    class Agent {
    public:
        int depot;
        std::vector<int> tasks;
        std::vector<int> route;
        double cost;

        Agent(int depot, TSPCache *cache, Solver *two_opt_solver)
                : depot(depot), cost(0.0), cache(cache), two_opt_solver(two_opt_solver) {
            route = {depot, depot};
        }

        [[nodiscard]] double get_add_cost(int new_task) const {
            const auto &inst = Instance::GetInstance();
            if (tasks.empty()) {
                return inst.Distance(depot, new_task) + inst.Distance(new_task, depot);
            }
            double best_cost = INF;
            for (int i = 1; i < route.size(); ++i) {
                double delta = inst.Distance(route[i - 1], new_task) + inst.Distance(new_task, route[i]) -
                               inst.Distance(route[i - 1], route[i]);
                if (cost + delta < best_cost) {
                    best_cost = cost + delta;
                }
            }
            return best_cost;
        }

        void assign_task(int task) {
            tasks.push_back(task);
            solve_tsp();
        }

        void assign_tasks(const std::vector<int> &task_list) {
            for (int task: task_list) {
                assign_task(task);
            }
            solve_tsp();
        }

        void remove_task(int task) {
            auto it = std::find(tasks.begin(), tasks.end(), task);
            if (it != tasks.end()) {
                tasks.erase(it);
                solve_tsp();
            }
        }

        void remove_tasks(const std::vector<int> &task_list) {
            for (int task: task_list) {
                remove_task(task);
            }
            solve_tsp();
        }

        double marginal_cost(int task) {
            if (tasks.size() <= 1) return cost;

            std::vector<int> temp_tasks;
            for (int t: tasks) {
                if (t != task) temp_tasks.push_back(t);
            }
            return cost - compute_tsp_cost(temp_tasks);
        }

        [[nodiscard]] double avg_distance_to(int task) const {
            const auto &inst = Instance::GetInstance();
            if (route.empty()) return INF;
            double sum = 0;
            for (int node: route) {
                sum += inst.Distance(task, node);
            }
            return sum / static_cast<double>(route.size());
        }

    private:
        const double INF = 1e18;
        TSPCache *cache;
        Solver *two_opt_solver;

        void solve_tsp() {
            if (tasks.empty()) {
                route = {depot, depot};
                cost = 0.0;
                return;
            }

            CacheKey key = tasks;
            std::sort(key.begin(), key.end());

            if (cache->contains(key)) {
                route = (*cache)[key].first;
                cost = (*cache)[key].second;
                return;
            }

            std::vector<int> new_route = {depot};
            new_route.insert(new_route.end(), tasks.begin(), tasks.end());
            new_route.push_back(depot);

            new_route = run_2opt(new_route);
            route = new_route;
            cost = calc_route_len(route);

            (*cache)[key] = {route, cost};
        }

        double compute_tsp_cost(const std::vector<int> &temp_tasks) {
            if (temp_tasks.empty()) return 0.0;
            CacheKey key = temp_tasks;
            std::sort(key.begin(), key.end());

            if (cache->contains(key)) {
                return (*cache)[key].second;
            }

            std::vector<int> new_route = {depot};
            new_route.insert(new_route.end(), temp_tasks.begin(), temp_tasks.end());
            new_route.push_back(depot);

            new_route = run_2opt(new_route);
            double c = calc_route_len(new_route);
            (*cache)[key] = {new_route, c};
            return c;
        }

        [[nodiscard]] std::vector<int> run_2opt(const std::vector<int> &r) const {
            std::vector<std::vector<int>> routes = {r};
            two_opt_solver->Solve(routes);
            return routes[0];
        }

        [[nodiscard]] static double calc_route_len(const std::vector<int> &r) {
            const auto &inst = Instance::GetInstance();
            double c = 0.0;
            for (int i = 0; i < r.size() - 1; ++i) {
                c += inst.Distance(r[i], r[i + 1]);
            }
            return c;
        }
    };

    class MarketSolver : public Solver {
    public:
        double time_limit = -1;
        int num_iterations = 20;
        const double INF = 1e18;

        void Configure(const std::unordered_map<std::string, std::string> &opts) override {
            if (opts.contains("time")) {
                time_limit = std::stod(opts.at("time"));
            }
            if (opts.contains("num_iter")) {
                num_iterations = std::stoi(opts.at("num_iter"));
            }
        }

        void Solve(std::vector<std::vector<int>> &routes) override {
            std::mt19937 rnd(std::random_device{}());
            auto start_time = std::chrono::high_resolution_clock::now();
            auto &logger = app::Logger::GetInstance();
            const auto &inst = Instance::GetInstance();
            const std::vector<int> depots = inst.GetDepots();

            std::vector<int> unassigned_tasks = inst.GetCustomers();
            std::vector<Agent> agent_list;
            TSPCache cache;

            for (int depot: depots) {
                agent_list.emplace_back(depot, &cache, two_opt_solver.get());
            }

            double global_best_cost = INF;
            std::vector<std::vector<int>> best_routes(depots.size());

            for (int iter = 0; iter < num_iterations; ++iter) {
                if (time_limit > 0 && static_cast<double>(std::chrono::duration_cast<std::chrono::seconds>(
                        std::chrono::high_resolution_clock::now() - start_time).count()) > time_limit) {
                    break;
                }

                while (!unassigned_tasks.empty()) {
                    int task = unassigned_tasks.back();
                    unassigned_tasks.pop_back();

                    auto best_agent = std::min_element(agent_list.begin(), agent_list.end(),
                                                       [&task](const Agent &a, const Agent &b) {
                                                           return a.get_add_cost(task) <
                                                                  b.get_add_cost(task);
                                                       });

                    if (best_agent != agent_list.end()) {
                        best_agent->assign_task(task);
                    }
                }

                auto get_random_pair = [&rnd](size_t high) -> std::pair<int, int> {
                    if (high < 2) return {-1, -1};
                    int a = static_cast<int>(rnd() % high);
                    int b = static_cast<int>(rnd() % high);
                    while (a == b) {
                        b = static_cast<int>(rnd() % high);
                    }
                    return {a, b};
                };

                auto [id1, id2] = get_random_pair(agent_list.size());
                if (id1 >= 0 && id2 >= 0) {
                    auto [a1, a2] = std::tie(agent_list[id1], agent_list[id2]);
                    std::vector<int> tasks_to_move;
                    for (int task: a2.tasks) {
                        double mc2 = a2.marginal_cost(task);
                        double mc1 = a1.get_add_cost(task) - a1.cost;
                        if (mc1 < mc2) {
                            tasks_to_move.push_back(task);
                        }
                    }
                    a1.assign_tasks(tasks_to_move);
                    a2.remove_tasks(tasks_to_move);
                }

                std::tie(id1, id2) = get_random_pair(agent_list.size());
                if (id1 >= 0 && id2 >= 0) {
                    std::vector<int> to2, to1;
                    auto [a1, a2] = std::tie(agent_list[id1], agent_list[id2]);

                    for (int task: a1.tasks) {
                        if (a2.avg_distance_to(task) < a1.avg_distance_to(task)) {
                            to2.push_back(task);
                        }
                    }
                    for (int task: a2.tasks) {
                        if (a1.avg_distance_to(task) < a2.avg_distance_to(task)) {
                            to1.push_back(task);
                        }
                    }

                    a2.remove_tasks(to1);
                    a1.assign_tasks(to1);
                    a1.remove_tasks(to2);
                    a2.assign_tasks(to2);
                }

                double current_max = 0;
                for (const auto &agent: agent_list) {
                    current_max = std::max(current_max, agent.cost);
                }

                if (current_max < global_best_cost) {
                    global_best_cost = current_max;
                    for (int i = 0; i < agent_list.size(); ++i) {
                        best_routes[i] = agent_list[i].route;
                    }
                }

                if (iter < num_iterations - 1) {
                    for (auto &agent: agent_list) {
                        if (agent.tasks.empty()) continue;

                        std::vector<std::pair<int, double>> tasks_marginal_cost;
                        for (int task: agent.tasks) {
                            tasks_marginal_cost.emplace_back(task, agent.marginal_cost(task));
                        }
                        int drop_count = std::min(3, static_cast<int>(tasks_marginal_cost.size()));

                        std::nth_element(tasks_marginal_cost.begin(), tasks_marginal_cost.begin() + (drop_count - 1),
                                         tasks_marginal_cost.end(),
                                         [](const auto &a, const auto &b) { return a.second > b.second; });

                        std::vector<int> task_to_remove;
                        for (int i = 0; i < drop_count; ++i) {
                            int task = tasks_marginal_cost[i].first;
                            unassigned_tasks.push_back(task);
                            task_to_remove.push_back(task);
                        }
                        agent.remove_tasks(task_to_remove);
                    }
                }
                //std::cerr << global_best_cost << std::endl;
                logger.AddNewSolution("iter: " + std::to_string(iter), global_best_cost);
            }
            routes = best_routes;
        }

    private:
        std::unique_ptr<Solver> two_opt_solver = SolverFactory::Create("two-opt");
    };

    static bool reg_market = (SolverFactory::RegisterSolver("market", []() {
        return std::make_unique<MarketSolver>();
    }), true);

} // namespace mdmtsp_minmax