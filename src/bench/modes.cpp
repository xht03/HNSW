#include "bench/modes.h"

#include "bench/handoff.h"
#include "bench/numa.h"
#include "bench/point.h"
#include "bench/replicas.h"
#include "vec_io.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unistd.h>
#include <unordered_set>
#include <vector>

#ifdef HNSW_VISIT_TRACE
// 本地补丁的定义端（见 third_party/HNSWLIB-PATCH.md）。
namespace hnswlib {
unsigned int* g_hnsw_visit_counts = nullptr;
unsigned long long* g_hnsw_list_reads = nullptr;
unsigned long long* g_hnsw_neighbors_scanned = nullptr;
thread_local HnswQueryTrace* g_hnsw_query_trace = nullptr;
}  // namespace hnswlib
#endif

namespace {
// 把"每条记录都该带的条件"统一塞进 JSON。
JsonObj make_base_json(const Args& a, const EnvInfo& env, const char* tsbuf, const char* record_type) {
    JsonObj j;
    j.str("record_type", record_type);
    j.str("timestamp", tsbuf);
    j.str("hostname", env.hostname);
    j.str("kernel", env.kernel);
    j.str("cpu_model", env.cpu_model_name);
    j.num("cpu_total", env.ncpu);
    j.num("numa_nodes", env.nnuma);
    j.str("thp", env.thp);
    j.str("governor", env.governor);
    j.str("numa_balancing", env.numa_balancing);
    j.str("loadavg", env.loadavg);
    j.str("dataset", a.dataset);
    j.str("metric", "l2");
    j.str("index_type", "hnswlib-v0.8.0");
    j.num("M", static_cast<long long>(a.M));
    j.num("ef_construction", static_cast<long long>(a.efc));
    j.num("seed", static_cast<long long>(a.seed));
    j.num("k", static_cast<long long>(a.k));
    j.str("memory_policy", a.memory_policy);
    j.str("index_policy", a.index_policy);
    j.str("metrics", a.metrics ? "on" : "off");
    j.str("cpu_list_requested", a.cpus);
    j.num("replicas", static_cast<long long>(a.replicas));
    {
        std::string rn = "[";
        for (size_t i = 0; i < a.replica_nodes.size(); ++i) {
            if (i) rn += ",";
            rn += std::to_string(a.replica_nodes[i]);
        }
        rn += "]";
        j.raw("replica_nodes_requested", rn);
    }
    if (!a.tag.empty()) j.str("tag", a.tag);
    return j;
}


}  // namespace

Emitter::Emitter(const std::string& path) {
    if (!path.empty()) {
        out_.open(path, std::ios::app);
        if (!out_) { ok_ = false; return; }
    }
}

void Emitter::operator()(const JsonObj& j) {
    const std::string line = j.dump();
    if (out_) { out_ << line << "\n"; out_.flush(); }
    std::cout << line << "\n";
}

int run_handoff_mode(const Args& a, const EnvInfo& env, const char* tsbuf,
                     Emitter& emit, const std::vector<int>& cpus) {
    auto base_json = [&](const char* t) { return make_base_json(a, env, tsbuf, t); };
    const std::string arm = a.ho_arm;
    const std::string kind = a.ho_kind;
    const bool check = (kind == "check");
    const bool diag = (kind == "diag");
    const bool stress = (kind == "stress");
    const bool seg_arm = arm == "B";
    if (!seg_arm && arm != "I0")
        throw std::runtime_error("--ho-arm accepts B or I0");
    if (kind != "check" && kind != "perf" && kind != "diag" &&
        kind != "stress")
        throw std::runtime_error("--ho-kind 只接受 check|perf|diag|stress");
    if (a.index.empty() || a.query.empty())
        throw std::runtime_error("handoff 需要 --query/--index");
    if (a.threads.size() != 1 || a.threads[0] != 40)
        throw std::runtime_error("handoff 固定 40 个 worker（10/node）");
    if (a.efs.size() != 1 || a.efs[0] != 120)
        throw std::runtime_error("handoff 固定 ef=120");
    if (a.k != 10) throw std::runtime_error("handoff 固定 k=10");
    if (a.metrics) throw std::runtime_error("handoff 必须 --metrics off");
    if (a.index_policy != "interleave:0,1,2,3")
        throw std::runtime_error(
            "handoff 必须显式 --index-policy interleave:0,1,2,3");
    if (a.replicas != 1) throw std::runtime_error("handoff 只接受单副本");
    // 7A：qid 段必须按 4 对齐（初始派发 qid%4 与本地顺序一致）；正式
    // 评价仍是 6000–9999，标定段是 5000–5999。
    if (a.qid_begin % 4 != 0 || a.qid_count % 4 != 0 || a.qid_count == 0)
        throw std::runtime_error("handoff: qid 段必须按 4 对齐");
    if (a.qid_begin != 6000 && a.qid_begin != 5000)
        throw std::runtime_error("handoff: 只允许 qid 6000-9999 或 5000-5999");
    if (a.qid_begin == 6000 && a.qid_count != 4000)
        throw std::runtime_error("handoff: 6000 段固定 4000 条");
    if (a.qid_begin == 5000 && a.qid_count != 1000)
        throw std::runtime_error("handoff: 5000 段固定 1000 条");
    if (a.ho_inflight != 80)
        throw std::runtime_error("handoff 本轮固定 80 条在途");
    if (seg_arm) {
#ifdef HNSW_SEG_LEVEL0
        if (a.seg_layout.empty())
            throw std::runtime_error("G 臂必须 --seg-layout");
        if (!a.seg_bind.empty() && a.seg_bind != "node")
            throw std::runtime_error("G 臂必须 --seg-bind node");
#else
        throw std::runtime_error(
            "该二进制未编译 HNSW_SEG_LEVEL0，不能跑 G 臂");
#endif
    }
    if (arm == "I0" || arm == "I1") {
        if (!a.seg_layout.empty())
            throw std::runtime_error("I0/I1 使用 5C 原页交错索引，不能给 --seg-layout");
    }
    if (check) {
        if (a.ho_dump.empty() || a.ho_route.empty())
            throw std::runtime_error("handoff-check 需要 --ho-dump/--ho-route");
        if (!a.ho_diag_out.empty())
            throw std::runtime_error("handoff-check 不写逐请求时间");
        if (seg_arm && a.ho_n2o.empty())
            throw std::runtime_error("G 臂 check 需要 --ho-n2o 映回原图 id");
    } else if (stress) {
        if (!a.ho_dump.empty() || !a.ho_route.empty() || !a.ho_diag_out.empty())
            throw std::runtime_error("handoff-stress 不写 dump/route/逐请求时间");
        if (a.ho_warmup_requests != 0 || a.ho_stress_cycles < 2)
            throw std::runtime_error(
                "handoff-stress 需要 --ho-warmup-requests 0 且循环数 >= 2");
    } else if (diag) {
        if (a.ho_diag_out.empty())
            throw std::runtime_error("handoff-diag 需要 --ho-diag-out");
        if (!a.ho_dump.empty() || !a.ho_route.empty())
            throw std::runtime_error("handoff-diag 不写 dump/route");
        if (a.ho_diag_cycles < 4)
            throw std::runtime_error("handoff-diag 至少 4 个完整循环");
        if (a.ho_warmup_requests % a.qid_count != 0)
            throw std::runtime_error("预热请求数必须是整数个输入循环");
    } else {
        if (!a.ho_dump.empty() || !a.ho_route.empty() ||
            !a.ho_diag_out.empty())
            throw std::runtime_error(
                "handoff-perf 关闭 dump/route/逐请求时间");
        if (a.ho_warmup_requests == 0 || a.ho_timed_requests == 0)
            throw std::runtime_error("handoff-perf 必须给预热与正式请求数");
        if (a.ho_warmup_requests % a.qid_count != 0 ||
            a.ho_timed_requests % a.qid_count != 0)
            throw std::runtime_error("预热/正式请求数必须是整数个输入循环");
        if (a.ho_warmup_requests / a.qid_count != 80 ||
            a.ho_timed_requests / a.qid_count != 300)
            throw std::runtime_error(
                "handoff-perf 本轮固定 80 个预热循环 + 300 个正式循环");
    }

    const std::vector<int> c2n = build_cpu_to_node(env.ncpu);
    const CpuTopologyReport topo =
        assert_cpu_topology(cpus, c2n, a.threads[0]);

    vecio::VecSet qall = vecio::read_fvecs(a.query, 0);
    if (qall.dim != 128) throw std::runtime_error("handoff: 预期 128 维");
    if (qall.n < a.qid_begin + a.qid_count)
        throw std::runtime_error("handoff: query 文件行数不足");
    vecio::VecSet qs;
    qs.dim = qall.dim;
    qs.n = a.qid_count;
    qs.data.assign(
        qall.data.begin() + static_cast<std::ptrdiff_t>(a.qid_begin * qs.dim),
        qall.data.begin() +
            static_cast<std::ptrdiff_t>((a.qid_begin + a.qid_count) * qs.dim));

    hnswlib::L2Space space(qs.dim);
    const auto t_load0 = std::chrono::steady_clock::now();
    auto reps = load_replicas(space, a.index, 1, {}, a.index_policy,
                              a.seg_layout, a.seg_bind);
    const double load_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0)
            .count();
    if (reps.size() != 1) throw std::runtime_error("handoff 只接受单副本");
    auto* ix = reps[0].index;
    ix->setMetricsEnabled(false);
    ix->setEf(std::max(a.efs[0], a.k));

    HoSpec spec;
    spec.arm = arm;
    spec.kind = check ? HoKind::Check
                      : (stress ? HoKind::Stress
                                : (diag ? HoKind::Diag : HoKind::Perf));
    spec.k = a.k;
    spec.ef = a.efs[0];
    spec.threads = a.threads[0];
    spec.qid_begin = a.qid_begin;
    spec.qid_count = a.qid_count;
    spec.inflight = a.ho_inflight;
    spec.warmup_requests = check ? 0 : a.ho_warmup_requests;
    spec.timed_requests = a.ho_timed_requests;
    spec.diag_cycles = a.ho_diag_cycles;
    spec.stress_cycles = a.ho_stress_cycles;
    spec.dump = a.ho_dump;
    spec.route = a.ho_route;
    spec.diag_out = a.ho_diag_out;
    spec.census_prefix = a.ho_census_prefix;
    spec.n2o = a.ho_n2o;
    if (!a.ho_qid_order.empty()) {
        std::ifstream of(a.ho_qid_order, std::ios::binary | std::ios::ate);
        if (!of) throw std::runtime_error("打不开 --ho-qid-order");
        const std::streamoff bytes = of.tellg();
        if (bytes != static_cast<std::streamoff>(a.qid_count) * 4)
            throw std::runtime_error("--ho-qid-order 大小必须 = 4*qid_count");
        spec.order.resize(a.qid_count);
        of.seekg(0);
        of.read(reinterpret_cast<char*>(spec.order.data()), bytes);
        if (!of) throw std::runtime_error("读 --ho-qid-order 失败");
    }
    if (!a.ho_decision.empty()) {
        std::string derr;
        if (!load_decision_table(a.ho_decision, spec.decisions, derr))
            throw std::runtime_error("决策表: " + derr);
    }

    HoResult r = run_handoff(*ix, qs, cpus, c2n, spec);
    r.index_load_seconds = load_s;

    auto iarr = [](const std::vector<int>& v) {
        std::string s = "[";
        for (size_t i = 0; i < v.size(); ++i) {
            if (i) s += ",";
            s += std::to_string(v[i]);
        }
        return s + "]";
    };
    auto sarr = [](const std::vector<size_t>& v) {
        std::string s = "[";
        for (size_t i = 0; i < v.size(); ++i) {
            if (i) s += ",";
            s += std::to_string(v[i]);
        }
        return s + "]";
    };
    auto larr = [](const std::vector<long>& v) {
        std::string s = "[";
        for (size_t i = 0; i < v.size(); ++i) {
            if (i) s += ",";
            s += std::to_string(v[i]);
        }
        return s + "]";
    };

    JsonObj j = base_json("handoff");
    j.str("arm", r.arm);
    j.str("kind", r.kind);
    j.str("index", a.index);
    j.str("seg_layout", a.seg_layout);
    j.str("layout", r.index_layout);
    j.str("routing",
          seg_arm ? "entry_partition" : "qid_round_robin");
    j.str("pick_rule",
          (arm == "G2-序" || arm == "G2-序帮") ? "publish_seq_min"
                                               : (seg_arm ? "cont_first"
                                                          : "none"));
    j.boolean("help_steal",
              arm == "A" || arm == "G2-帮" || arm == "G2-序帮" || arm == "C" ||
                  arm == "B" || arm == "S" || arm == "I1");
    j.boolean("cont_help_remote", arm == "S");
    j.num("qid_begin", static_cast<long long>(r.qid_begin));
    j.num("qid_count", static_cast<long long>(r.qid_count));
    j.num("k", static_cast<long long>(r.k));
    j.num("ef_search", static_cast<long long>(std::max(a.efs[0], a.k)));
    j.num("thread_count", static_cast<long long>(r.threads));
    j.num("inflight", static_cast<long long>(r.inflight));
    j.num("warmup_requests", static_cast<long long>(r.warmup_requests));
    j.num("timed_or_diag_requests",
          static_cast<long long>(r.timed_or_diag_requests));
    j.num("total_requests", static_cast<long long>(r.total_requests));
    j.num("published", static_cast<long long>(r.published));
    j.num("completed", static_cast<long long>(r.completed));
    j.num("completed_after_warmup",
          static_cast<long long>(r.completed_after_warmup));
    j.num("cont_enqueued", static_cast<long long>(r.cont_enqueued));
    j.num("cont_popped", static_cast<long long>(r.cont_popped));
    j.num("peak_inflight", static_cast<long long>(r.peak_inflight));
    j.num("t0_ns", static_cast<long long>(r.t0_ns));
    j.num("t1_ns", static_cast<long long>(r.t1_ns));
    j.dbl("window_seconds", r.window_seconds, 9);
    j.dbl("warmup_seconds", r.warmup_seconds, 6);
    j.dbl("qps", r.qps, 3);
    j.dbl("qps_recomputed",
          r.window_seconds > 0.0
              ? static_cast<double>(r.timed_or_diag_requests) /
                    r.window_seconds
              : 0.0,
          3);
    j.dbl("index_load_seconds", r.index_load_seconds, 3);
    j.dbl("rss_mb", static_cast<double>(rss_mb()), 0);
    j.raw("init_enq_by_node", sarr(r.init_enq_by_node));
    j.raw("init_pop_by_node", sarr(r.init_pop_by_node));
    j.raw("cont_enq_by_node", sarr(r.cont_enq_by_node));
    j.raw("cont_pop_by_node", sarr(r.cont_pop_by_node));
    j.raw("queue_peak", sarr(r.queue_peak));
    j.num("duplicate_queries", static_cast<long long>(r.duplicate_queries));
    j.num("missing_queries", static_cast<long long>(r.missing_queries));
    j.num("bad_count_queries", static_cast<long long>(r.bad_count_queries));
    j.boolean("exactly_once", r.exactly_once);
    j.num("cross_node", static_cast<long long>(r.cross_node));
    j.num("same_node", static_cast<long long>(r.same_node));
    j.num("act_inplace", static_cast<long long>(r.act_inplace));
    j.num("act_handoff", static_cast<long long>(r.act_handoff));
    j.num("cross_decisions", static_cast<long long>(r.cross_decisions));
    j.num("cross_handoff", static_cast<long long>(r.cross_handoff));
    j.num("cross_inplace", static_cast<long long>(r.cross_inplace));
    if (!a.ho_decision.empty() && spec.decisions.enabled) {
        j.dbl("decision_delta_s_us", spec.decisions.delta_s_us, 6);
        std::string bj = "[";
        for (int bi = 0; bi < spec.decisions.n_buckets; ++bi) {
            const auto& b = spec.decisions.b[bi];
            if (bi) bj += ",";
            bj += "{\"lo\":" + std::to_string(b.lo) +
                  ",\"hi\":" + std::to_string(b.hi) +
                  ",\"w_us\":" + std::to_string(b.w_us) +
                  ",\"n\":" + std::to_string(b.n) + "}";
        }
        bj += "]";
        j.raw("decision_buckets", bj);
    }
    j.num("actual_handoff", static_cast<long long>(r.actual_handoff));
    j.num("helped_requests", static_cast<long long>(r.helped_requests));
    j.num("g1_violations", static_cast<long long>(r.g1_violations));
    j.num("help_success", static_cast<long long>(r.help_success_total));
    j.num("remote_probes", static_cast<long long>(r.remote_probes_total));
    j.num("probe_rounds", static_cast<long long>(r.probe_rounds_total));
    j.num("probe_empty_rounds", static_cast<long long>(r.probe_empty_total));
    j.num("pop_retries", static_cast<long long>(r.pop_retries_total));
    j.num("cont_help_opps", static_cast<long long>(r.cont_opps_total));
    j.num("cont_help_probes", static_cast<long long>(r.cont_probes_total));
    j.num("cont_help_fail_rounds", static_cast<long long>(r.cont_fail_total));
    j.num("cont_help_success", static_cast<long long>(r.cont_success_total));
    j.num("cont_remote_done", static_cast<long long>(r.cont_remote_done));
    {
        std::string m = "[";
        for (size_t i = 0; i < r.cont_success_matrix.size(); ++i) {
            if (i) m += ",";
            m += std::to_string(r.cont_success_matrix[i]);
        }
        m += "]";
        j.raw("cont_help_matrix", m);
    }
    j.num("stress_instances", static_cast<long long>(r.stress_instances));
    j.num("stress_bad_instances",
          static_cast<long long>(r.stress_bad_instances));
    j.str("dump", r.dump_path);
    j.str("route", r.route_path);
    j.str("diag_out", r.diag_path);
    j.num("diag_records", static_cast<long long>(r.diag_records));
    j.raw("worker_node", iarr(r.worker_node));
    {
        std::string rc, ob, pc, pp, dn, ud, ld, ws, hs, rp, pr, pe, rx, wb;
        std::string co, cp, cf, cs;
        for (size_t i = 0; i < r.workers.size(); ++i) {
            const HoWorkerInfo& w = r.workers[i];
            if (i) {
                rc += ","; ob += ","; pc += ","; pp += ",";
                dn += ","; ud += ","; ld += ","; ws += ",";
                hs += ","; rp += ","; pr += ","; pe += ","; rx += ",";
                wb += ","; co += ","; cp += ","; cf += ","; cs += ",";
            }
            rc += std::to_string(w.requested_cpu);
            ob += std::to_string(w.observed_cpu);
            pc += std::to_string(w.proc_cpu);
            pp += std::to_string(w.post_cpu);
            dn += std::to_string(w.done);
            ud += std::to_string(w.upper_done);
            ld += std::to_string(w.l0_done);
            ws += std::to_string(w.ws_node);
            hs += std::to_string(w.help_success);
            rp += std::to_string(w.remote_probes);
            pr += std::to_string(w.probe_rounds);
            pe += std::to_string(w.probe_empty);
            rx += std::to_string(w.pop_retries);
            wb += std::to_string(w.ws_bind_rc);
            co += std::to_string(w.cont_opps);
            cp += std::to_string(w.cont_probes);
            cf += std::to_string(w.cont_fail);
            cs += std::to_string(w.cont_success);
        }
        j.raw("worker_requested_cpu", "[" + rc + "]");
        j.raw("worker_observed_cpu", "[" + ob + "]");
        j.raw("worker_proc_cpu", "[" + pc + "]");
        j.raw("worker_post_cpu", "[" + pp + "]");
        j.raw("worker_done", "[" + dn + "]");
        j.raw("worker_upper_done", "[" + ud + "]");
        j.raw("worker_l0_done", "[" + ld + "]");
        j.raw("worker_ws_node", "[" + ws + "]");
        j.raw("worker_help_success", "[" + hs + "]");
        j.raw("worker_remote_probes", "[" + rp + "]");
        j.raw("worker_probe_rounds", "[" + pr + "]");
        j.raw("worker_probe_empty", "[" + pe + "]");
        j.raw("worker_pop_retries", "[" + rx + "]");
        j.raw("worker_ws_bind_rc", "[" + wb + "]");
        j.raw("worker_cont_opps", "[" + co + "]");
        j.raw("worker_cont_probes", "[" + cp + "]");
        j.raw("worker_cont_fail", "[" + cf + "]");
        j.raw("worker_cont_success", "[" + cs + "]");
    }
    j.raw("topology_per_node_counts", iarr(topo.per_node_counts));
    {
        std::vector<size_t> pkg(topo.package_id.begin(), topo.package_id.end());
        std::vector<size_t> core(topo.core_id.begin(), topo.core_id.end());
        j.raw("topology_package_id", sarr(pkg));
        j.raw("topology_core_id", sarr(core));
    }
    j.raw("seg_node", iarr(r.seg_node));
    j.raw("seg_start", larr(r.seg_start));
    j.raw("seg_count", larr(r.seg_count));
    j.num("seg_mbind_rc", r.seg_mbind_rc);
    j.str("census_pre", r.census_pre);
    j.str("census_post", r.census_post);
    j.str("seg_evidence_pre", r.seg_evidence_pre);
    j.str("seg_evidence_post", r.seg_evidence_post);
    j.raw("index_pages_pre", larr(r.index_pages_pre));
    j.raw("index_pages_post", larr(r.index_pages_post));
    j.num("index_sampled_pre", r.index_sampled_pre);
    j.num("index_sampled_post", r.index_sampled_post);
    j.num("index_failed_pre", r.index_failed_pre);
    j.num("index_failed_post", r.index_failed_post);
    j.raw("queue_pages_pre", larr(r.queue_pages_pre));
    j.raw("task_pages_pre", larr(r.task_pages_pre));
    j.num("queue_sampled_pre", r.queue_sampled_pre);
    j.num("queue_failed_pre", r.queue_failed_pre);
    j.num("task_sampled_pre", r.task_sampled_pre);
    j.num("task_failed_pre", r.task_failed_pre);
    emit(j);
    std::cerr << "[handoff] arm=" << arm << " kind=" << kind
              << " published=" << r.published << " completed=" << r.completed
              << " peak=" << r.peak_inflight;
    if (!check) std::cerr << " window=" << r.window_seconds << "s qps=" << r.qps;
    if (check)
        std::cerr << " cross=" << r.cross_node << " same=" << r.same_node
                  << " exactly_once=" << (r.exactly_once ? 1 : 0);
    std::cerr << "\n";
    free_replicas(reps);
    return 0;
}
