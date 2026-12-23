// Replay the compact start/finish DAG. All costs and checked sums are integer ns.
// Build with: c++ -O3 -std=c++17 -pthread parallel_replay.cpp -o replay
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace fs = std::filesystem;
using Node = uint32_t;
using Time = uint64_t;
constexpr Node none = std::numeric_limits<Node>::max();
constexpr Time inf = std::numeric_limits<Time>::max();
struct Edge { Node a, b; };
struct Shard { size_t first, count, edge_start, edges; };
struct Timing { Time start, finish, slack, cost; };
static_assert(sizeof(Edge) == 8 && sizeof(Timing) == 32);

void check(bool ok, const std::string &message) {
    if (!ok) throw std::runtime_error(message);
}

uint64_t number(const std::string &arg) {
    check(!arg.empty() && arg.find_first_not_of("0123456789") == std::string::npos,
          "expected unsigned integer");
    return std::stoull(arg);
}

template<class T>
void read_part(const fs::path &path, std::vector<T> &v, size_t first, size_t count) {
    std::ifstream f(path, std::ios::binary);
    check(f && fs::file_size(path) == count * sizeof(T), "incorrect file size: " + path.string());
    if (count) {
        f.read(reinterpret_cast<char *>(v.data() + first), count * sizeof(T));
        check(bool(f), "incomplete graph file");
    }
}

struct Graph {
    std::string id;
    std::vector<Time> cost;
    std::vector<Node> offset, successors, indegree;

    Graph(const fs::path &dir, size_t workers) {
        uint16_t endian = 1;
        check(*reinterpret_cast<char *>(&endian) == 1, "little-endian host required");
        std::ifstream f(dir / "layout");
        std::string format;
        size_t parts = 0, shared = 0;
        check(fs::exists(dir / "manifest.json") && (f >> format >> id >> parts >> shared)
              && format == "TRSI1" && parts && id.size() == 32
              && id.find_first_not_of("0123456789abcdef") == std::string::npos,
              "incomplete or unsupported graph");
        std::vector<Shard> shards;
        size_t events = 0, edges = 0;
        for (size_t i = 0; i < parts; ++i) {
            size_t count = 0, arcs = 0;
            check((f >> count >> arcs) && count && count <= none / 2 - events
                  && arcs <= none - edges, "invalid shard sizes");
            shards.push_back({events, count, edges, arcs});
            events += count;
            edges += arcs;
        }
        check(shared <= none - edges, "too many arcs for uint32 format");
        cost.resize(events);
        std::vector<Edge> links(edges + shared);
        std::atomic<size_t> cursor{0};
        std::vector<std::future<void>> reads;
        auto load = [&]() {
                for (size_t i; (i = cursor.fetch_add(1)) < parts;) {
                    auto s = shards[i];
                    auto prefix = std::to_string(i);
                    read_part(dir / (prefix + ".ns"), cost, s.first, s.count);
                    read_part(dir / (prefix + ".edges"), links, s.edge_start, s.edges);
                    for (size_t j = s.edge_start; j < s.edge_start + s.edges; ++j) {
                        auto &e = links[j];
                        check(std::max(e.a,e.b) < 2 * s.count, "bad local edge");
                        e.a += 2 * s.first;
                        e.b += 2 * s.first;
                    }
                }
        };
        for (size_t w = 1; w < std::min(workers, parts); ++w) {
            try {
                reads.push_back(std::async(std::launch::async, load));
            } catch (const std::system_error &e) {
                if (e.code() != std::errc::operation_not_permitted &&
                    e.code() != std::errc::resource_unavailable_try_again) throw;
                std::cerr << "Concurrent reads unavailable, continuing with "
                          << reads.size()+1 << " reader(s)\n";
                break;
            }
        }
        load();
        read_part(dir / "shared.edges", links, edges, shared);
        for (auto &read : reads) read.get();
        // CSR for zero-cost dependencies. Duration edges 2*i -> 2*i+1 are implicit.
        offset.resize(2 * events + 1);
        indegree.resize(2 * events);
        for (size_t i = 0; i < events; ++i) indegree[2*i+1] = 1;
        for (auto e : links) {
            check(std::max(e.a, e.b) < 2 * events && e.a / 2 != e.b / 2
                  && indegree[e.b] != none, "invalid dependency");
            ++offset[e.a+1];
            ++indegree[e.b];
        }
        for (size_t i = 1; i < offset.size(); ++i) offset[i] += offset[i-1];
        successors.resize(links.size());
        auto pos = offset;
        for (auto e : links) successors[pos[e.a]++] = e.b;
    }
};

struct Result {
    Time duration;
    std::vector<Node> path;
    std::vector<Time> earliest, latest;

    Result(const Graph &g, const std::set<size_t> &sinks) {
        const Node n = g.indegree.size();
        auto degree = g.indegree;
        std::vector<Node> parent(n, none), order;
        earliest.resize(n);
        order.reserve(n);
        for (Node i = 0; i < n; i += 2) if (!degree[i]) order.push_back(i);
        for (size_t head = 0; head < order.size(); ++head) {
            Node v = order[head];
            auto relax = [&](Node w, Time cost) {
                check(cost < inf - earliest[v], "nanosecond overflow");
                Time t = earliest[v] + cost;
                if (parent[w] == none || earliest[w] < t) {
                    earliest[w] = t;
                    parent[w] = v;
                }
                if (!--degree[w]) order.push_back(w);
            };
            if (!(v & 1)) relax(v+1, g.cost[v/2]);
            for (Node p = g.offset[v]; p < g.offset[v+1]; ++p) relax(g.successors[p], 0);
        }
        check(order.size() == n, "cycle in dependency graph");
        Node end = none;
        for (Node v : order) {
            if ((v & 1) && (sinks.empty() || sinks.count(v/2))
                && (end == none || earliest[v] > earliest[end])) end = v;
        }
        check(end != none, "unknown sink");
        duration = earliest[end];
        // A remote start -> local finish may dominate. Only count traversed work edges.
        for (Node v = end; parent[v] != none; v = parent[v]) {
            if ((v & 1) && parent[v] == v - 1) path.push_back(v/2);
        }
        std::reverse(path.begin(),path.end());
        latest.assign(n,inf);
        if (sinks.empty()) std::fill(latest.begin(),latest.end(),duration);
        else for (size_t s : sinks) latest[2*s+1] = duration;
        for (auto it = order.rbegin(); it != order.rend(); ++it) {
            Node v = *it;
            if (!(v & 1) && latest[v+1] != inf)
                latest[v] = std::min(latest[v],latest[v+1] - g.cost[v/2]);
            for (Node p = g.offset[v]; p < g.offset[v+1]; ++p)
                latest[v] = std::min(latest[v],latest[g.successors[p]]);
        }
    }

    void save(const fs::path &out, const Graph &g) const {
        std::ofstream table(out/"timing.bin",std::ios::binary);
        std::ofstream chain(out/"path.bin",std::ios::binary);
        for (size_t i = 0; i < g.cost.size(); ++i) {
            Time start = earliest[2*i], finish = earliest[2*i+1], limit = latest[2*i+1];
            // Slack of the work edge, excluding any wait at its finish milestone.
            Timing row{start,finish,limit==inf ? inf : limit-start-g.cost[i],g.cost[i]};
            table.write(reinterpret_cast<const char *>(&row),sizeof row);
        }
        if (!path.empty()) chain.write(reinterpret_cast<const char *>(path.data()),path.size()*sizeof(Node));
        table.close();
        chain.close();
        check(bool(table) && bool(chain),"cannot save replay");
    }
};

int main(int argc, char **argv) try {
    if (argc < 3 || std::string(argv[1])=="--help") {
        std::cerr << "Usage: replay GRAPH NEW_RESULT [--workers N] [--sink INDEX] "
                     "[--zero INDEX] [--cost-ns INDEX NS] [--measured-ms MS]\n"
                     "Use global event indices from profile_query. Sinks and cost edits may repeat.\n";
        return argc == 2 && std::string(argv[1])=="--help" ? 0 : 2;
    }
    std::set<size_t> sinks;
    std::map<size_t,Time> edits;
    double measured = 0;
    size_t workers = 1;
    for (int i=3; i<argc; ++i) {
        std::string arg=argv[i];
        check(++i<argc,"missing value");
        std::string value=argv[i];
        if (arg=="--workers") workers=number(value);
        else if (arg=="--measured-ms") {
            size_t used;
            measured=std::stod(value,&used);
            check(used==value.size() && measured>0 && std::isfinite(measured),"invalid measurement");
        } else if (arg=="--sink") sinks.insert(number(value));
        else if (arg=="--zero" || arg=="--cost-ns") {
            if (arg=="--cost-ns") check(++i<argc,"missing cost");
            check(edits.emplace(number(value),arg=="--zero"?0:number(argv[i])).second,"duplicate cost");
        } else throw std::runtime_error("unknown option: "+arg);
    }
    check(workers>0,"workers must be positive");
    fs::path out=argv[2];
    check(!fs::exists(out),"result already exists");
    Graph g(argv[1],workers);
    for (auto s : sinks) check(s<g.cost.size(),"unknown sink");
    for (auto e : edits) check(e.first<g.cost.size(),"unknown event");
    Time parent=0;
    if (!edits.empty()) {
        parent=Result(g,sinks).duration;
        for (auto e : edits) g.cost[e.first]=e.second;
    }
    Result run(g,sinks);
    if (edits.empty()) parent=run.duration;
    check(fs::create_directory(out),"cannot create fresh result");
    run.save(out,g);
    std::ostringstream json;
    json << std::setprecision(17) << "{\"graph_id\":\"" << g.id << "\",\"events\":" << g.cost.size()
         << ",\"duration_ns\":" << run.duration << ",\"duration_ms\":" << run.duration/1e6
         << ",\"parent_ms\":" << parent/1e6 << ",\"savings_ms\":" << (double(parent)-run.duration)/1e6
         << ",\"path_events\":" << run.path.size() << ",\"sinks\":[";
    bool first=true;
    for (auto s : sinks) { if (!first) json << ','; json<<s; first=false; }
    json << "],\"cost_ns\":{";
    first=true;
    for (auto [i,t] : edits) { if (!first) json << ','; json << '"' << i << "\":" << t; first=false; }
    json << "}";
    if (measured>0) json << ",\"measured_parent_ms\":" << measured
                         << ",\"replay_error_ms\":" << std::abs(parent/1e6-measured)
                         << ",\"delta_ms\":" << parent/1e6-measured;
    json << "}";
    std::ofstream result(out/"result.json");
    result << json.str() << '\n';
    result.close();
    check(bool(result),"cannot write result");
    std::cout << json.str() << '\n';
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
