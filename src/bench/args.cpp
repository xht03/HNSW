#include "bench/args.h"
#include "bench/platform.h"

#include <cstdlib>
#include <iostream>
#include <sstream>
#include <stdexcept>

std::vector<size_t> parse_size_list(const std::string& s) {
    std::vector<size_t> v;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        tok = trim(tok);
        if (!tok.empty()) v.push_back(static_cast<size_t>(std::stoull(tok)));
    }
    if (v.empty()) throw std::runtime_error("空列表: " + s);
    return v;
}

void usage() {
    std::cerr << "Run python3 run.py --help for the v0 and interleave configurations.\n";
}

Args parse_args(int argc, char** argv) {
    Args a;
    auto need = [&](int& i, const char* what) -> std::string {
        if (i + 1 >= argc) throw std::runtime_error(std::string("缺少参数: ") + what);
        return argv[++i];
    };
    for (int i = 1; i < argc; ++i) {
        std::string f = argv[i];
        if (f == "--mode") {
            const std::string v = need(i, "--mode");
            if (v == "batch4-check") { a.mode = "batch4"; a.batch_mode = "check"; }
            else if (v == "batch4-perf") { a.mode = "batch4"; a.batch_mode = "perf"; }
            else a.mode = v;
        }
        else if (f == "--base") a.base = need(i, "--base");
        else if (f == "--query") a.query = need(i, "--query");
        else if (f == "--gt") a.gt = need(i, "--gt");
        else if (f == "--index") a.index = need(i, "--index");
        else if (f == "--out") a.out = need(i, "--out");
        else if (f == "--trace-csv") a.trace_csv = need(i, "--trace-csv");
        else if (f == "--trace-bin") a.trace_bin = need(i, "--trace-bin");
        else if (f == "--map-bin") a.map_bin = need(i, "--map-bin");
        else if (f == "--dataset") a.dataset = need(i, "--dataset");
        else if (f == "--tag") a.tag = need(i, "--tag");
        else if (f == "--cpus") a.cpus = need(i, "--cpus");
        else if (f == "--sched") a.sched = need(i, "--sched");
        else if (f == "--memory-policy") a.memory_policy = need(i, "--memory-policy");
        else if (f == "--index-policy") a.index_policy = need(i, "--index-policy");
        else if (f == "--seg-layout") a.seg_layout = need(i, "--seg-layout");
        else if (f == "--seg-bind") a.seg_bind = need(i, "--seg-bind");
        else if (f == "--five-arm") a.five_arm = need(i, "--five-arm");
        else if (f == "--five-rounds")
            a.five_rounds = std::stoull(need(i, "--five-rounds"));
        else if (f == "--five-warmup")
            a.five_warmup = std::stoull(need(i, "--five-warmup"));
        else if (f == "--target-seconds")
            a.five_target_seconds = std::stod(need(i, "--target-seconds"));
        else if (f == "--expect-timed-rounds")
            a.five_expect_rounds = std::stoull(need(i, "--expect-timed-rounds"));
        else if (f == "--five-diag") {
            const std::string v = need(i, "--five-diag");
            if (v == "on") a.five_diag = true;
            else if (v == "off") a.five_diag = false;
            else throw std::runtime_error("--five-diag 只接受 on|off");
        }
        else if (f == "--latency-prefix")
            a.latency_prefix = need(i, "--latency-prefix");
        else if (f == "--rounds-out") a.rounds_out = need(i, "--rounds-out");
        else if (f == "--trace-qid-bin")
            a.trace_qid_bin = need(i, "--trace-qid-bin");
        else if (f == "--page-census") a.page_census = need(i, "--page-census");
        else if (f == "--seg-evidence") a.seg_evidence = need(i, "--seg-evidence");
        else if (f == "--predict-model") a.predict_model = need(i, "--predict-model");
        else if (f == "--predict-cap") a.predict_cap = std::stod(need(i, "--predict-cap"));
        else if (f == "--dispatch-out") a.dispatch_out = need(i, "--dispatch-out");
        else if (f == "--predict-qid-base")
            a.predict_qid_base = std::stoull(need(i, "--predict-qid-base"));
        else if (f == "--runtime") {
            const std::string v = need(i, "--runtime");
            if (v != "old" && v != "controlled")
                throw std::runtime_error("--runtime 只接受 old|controlled");
            a.runtime = v;
        }
        else if (f == "--check-dump") a.check_dump = need(i, "--check-dump");
        else if (f == "--check-max-passes") a.check_max_passes = std::stoull(need(i, "--check-max-passes"));
        else if (f == "--metrics") {
            const std::string v = need(i, "--metrics");
            if (v == "on") a.metrics = true;
            else if (v == "off") a.metrics = false;
            else throw std::runtime_error("--metrics 只接受 on|off");
        }
        else if (f == "--M") a.M = std::stoull(need(i, "--M"));
        else if (f == "--efc") a.efc = std::stoull(need(i, "--efc"));
        else if (f == "--seed") a.seed = std::stoull(need(i, "--seed"));
        else if (f == "--k") a.k = std::stoull(need(i, "--k"));
        else if (f == "--limit-n") a.limit_n = std::stoull(need(i, "--limit-n"));
        else if (f == "--limit-nq") a.limit_nq = std::stoull(need(i, "--limit-nq"));
        else if (f == "--efs") a.efs = parse_size_list(need(i, "--efs"));
        else if (f == "--threads") a.threads = parse_size_list(need(i, "--threads"));
        else if (f == "--warmup") a.warmup = std::stoull(need(i, "--warmup"));
        else if (f == "--min-seconds") a.min_seconds = std::stod(need(i, "--min-seconds"));
        else if (f == "--repeats") a.repeats = std::stoull(need(i, "--repeats"));
        else if (f == "--lat-cap") a.lat_cap = std::stoull(need(i, "--lat-cap"));
        else if (f == "--build-threads") a.build_threads = std::stoull(need(i, "--build-threads"));
        else if (f == "--query-skew") a.query_skew = std::stod(need(i, "--query-skew"));
        else if (f == "--hot-ids") a.hot_ids = need(i, "--hot-ids");
        else if (f == "--hot-budget") {
            const std::string v = need(i, "--hot-budget");
            // 只接受三档，避免事后自行扩展档位。
            if (v == "0") a.hot_budget_pct = 0;
            else if (v == "0.10" || v == "10") a.hot_budget_pct = 10;
            else if (v == "0.30" || v == "30") a.hot_budget_pct = 30;
            else throw std::runtime_error("--hot-budget 只接受 0 | 0.10 | 0.30");
        }
        else if (f == "--hot-nodes") a.hot_nodes = std::stoull(need(i, "--hot-nodes"));
        else if (f == "--hot-direct") a.hot_direct = true;
        else if (f == "--hot-slots") a.hot_slots = std::stoull(need(i, "--hot-slots"));
        else if (f == "--hot-budget-bytes") a.hot_budget_bytes = std::stoull(need(i, "--hot-budget-bytes"));
        else if (f == "--arm") {
            const std::string v = need(i, "--arm");
            if (v != "N0" && v != "Q0" && v != "G" && v != "B" && v != "U")
                throw std::runtime_error("--arm 只接受 N0|Q0|G|B|U");
            a.arm = v;
        }
        else if (f == "--centers-bin") a.centers_bin = need(i, "--centers-bin");
        else if (f == "--hot-sets-dir") a.hot_sets_dir = need(i, "--hot-sets-dir");
        else if (f == "--qid-begin") a.qid_begin = std::stoull(need(i, "--qid-begin"));
        else if (f == "--qid-count") a.qid_count = std::stoull(need(i, "--qid-count"));
        else if (f == "--batch-passes") a.batch_passes = std::stoull(need(i, "--batch-passes"));
        else if (f == "--batch-mode") {
            const std::string v = need(i, "--batch-mode");
            if (v != "check" && v != "perf")
                throw std::runtime_error("--batch-mode 只接受 check|perf");
            a.batch_mode = v;
            if (a.mode != "batch4")
                throw std::runtime_error("--batch-mode 只用于 --mode batch4");
        }
        else if (f == "--hot-set-k") a.hot_set_k = std::stoull(need(i, "--hot-set-k"));
        else if (f == "--hot-reserve-bytes")
            a.hot_reserve_bytes = std::stoull(need(i, "--hot-reserve-bytes"));
        else if (f == "--batch-warmup-batches")
            a.batch_warmup_batches = std::stoull(need(i, "--batch-warmup-batches"));
        else if (f == "--batch-target-seconds")
            a.batch_target_seconds = std::stod(need(i, "--batch-target-seconds"));
        else if (f == "--check-exact-passes")
            a.check_exact_passes = std::stoull(need(i, "--check-exact-passes"));
        else if (f == "--calib-target")
            a.calib_target = std::stod(need(i, "--calib-target"));
        else if (f == "--e2e-arm") a.e2e_arm = need(i, "--e2e-arm");
        else if (f == "--e2e-kind") {
            const std::string v = need(i, "--e2e-kind");
            if (v != "check" && v != "perf")
                throw std::runtime_error("--e2e-kind 只接受 check|perf");
            a.e2e_kind = v;
        }
        else if (f == "--e2e-warmup")
            a.e2e_warmup = std::stoull(need(i, "--e2e-warmup"));
        else if (f == "--e2e-target-seconds")
            a.e2e_target_seconds = std::stod(need(i, "--e2e-target-seconds"));
        else if (f == "--e2e-batches")
            a.e2e_batches = std::stoull(need(i, "--e2e-batches"));
        else if (f == "--e2e-expect-batches")
            a.e2e_expect_batches = std::stoull(need(i, "--e2e-expect-batches"));
        else if (f == "--e2e-batch-out")
            a.e2e_batch_out = need(i, "--e2e-batch-out");
        else if (f == "--e2e-dump-prefix")
            a.e2e_dump_prefix = need(i, "--e2e-dump-prefix");
        else if (f == "--e2e-census-prefix")
            a.e2e_census_prefix = need(i, "--e2e-census-prefix");
        else if (f == "--ho-arm") a.ho_arm = need(i, "--ho-arm");
        else if (f == "--ho-kind") {
            const std::string v = need(i, "--ho-kind");
            if (v != "check" && v != "perf" && v != "diag" &&
                v != "stress")
                throw std::runtime_error(
                    "--ho-kind 只接受 check|perf|diag|stress");
            a.ho_kind = v;
        }
        else if (f == "--ho-inflight")
            a.ho_inflight = std::stoull(need(i, "--ho-inflight"));
        else if (f == "--ho-warmup-requests")
            a.ho_warmup_requests = std::stoull(need(i, "--ho-warmup-requests"));
        else if (f == "--ho-timed-requests")
            a.ho_timed_requests = std::stoull(need(i, "--ho-timed-requests"));
        else if (f == "--ho-diag-cycles")
            a.ho_diag_cycles = std::stoull(need(i, "--ho-diag-cycles"));
        else if (f == "--ho-stress-cycles")
            a.ho_stress_cycles = std::stoull(need(i, "--ho-stress-cycles"));
        else if (f == "--ho-dump") a.ho_dump = need(i, "--ho-dump");
        else if (f == "--ho-route") a.ho_route = need(i, "--ho-route");
        else if (f == "--ho-diag-out") a.ho_diag_out = need(i, "--ho-diag-out");
        else if (f == "--ho-census-prefix")
            a.ho_census_prefix = need(i, "--ho-census-prefix");
        else if (f == "--ho-n2o") a.ho_n2o = need(i, "--ho-n2o");
        else if (f == "--ho-qid-order")
            a.ho_qid_order = need(i, "--ho-qid-order");
        else if (f == "--ho-decision")
            a.ho_decision = need(i, "--ho-decision");
        else if (f == "--ho-split-qids")
            a.ho_split_qids = need(i, "--ho-split-qids");
        else if (f == "--ho-split-limit")
            a.ho_split_limit = std::stoull(need(i, "--ho-split-limit"));
        else if (f == "--ho-split-out")
            a.ho_split_out = need(i, "--ho-split-out");
        else if (f == "--ho-sched-out")
            a.ho_sched_out = need(i, "--ho-sched-out");
        else if (f == "--replicas") a.replicas = std::stoull(need(i, "--replicas"));
        else if (f == "--replica-nodes") {
            a.replica_nodes.clear();
            std::stringstream ss(need(i, "--replica-nodes"));
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                tok = trim(tok);
                if (!tok.empty()) a.replica_nodes.push_back(std::stoi(tok));
            }
        }
        else if (f == "--no-recall") a.no_recall = true;
        else if (f == "-h" || f == "--help") { usage(); std::exit(0); }
        else throw std::runtime_error("未知参数: " + f + "（--help 看用法）");
    }
    return a;
}
