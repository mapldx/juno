#include "juno/runtime.h"
#include "juno/sme2.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

namespace {

constexpr int default_threads = 2;
constexpr int default_tokens = 128;
constexpr int warmup_tokens = 16;

const char * benchmark_prompt =
    "Turn this private voice memo into a concise reminder with a title, deadline, and checklist:\n\n"
    "\"Before Friday, send Maya the revised launch deck, confirm the 2 PM demo with the design "
    "team, and ask Leo whether the battery results are ready. Do not publish anything until Maya "
    "approves the final numbers.\"";

bool interactive_stderr() {
    return isatty(STDERR_FILENO) != 0;
}

const char * green() {
    return interactive_stderr() ? "\033[32m" : "";
}

const char * yellow() {
    return interactive_stderr() ? "\033[33m" : "";
}

const char * dim() {
    return interactive_stderr() ? "\033[2m" : "";
}

const char * reset() {
    return interactive_stderr() ? "\033[0m" : "";
}

class Spinner {
public:
    explicit Spinner(std::string label) : label_(std::move(label)), animated_(interactive_stderr()) {
        if (!animated_) {
            std::fprintf(stderr, "%s...\n", label_.c_str());
            return;
        }
        thread_ = std::thread([this] {
            static const char * frames[] = {"◐", "◓", "◑", "◒"};
            size_t frame = 0;
            while (!stopped_.load()) {
                std::fprintf(stderr, "\r%s %s", frames[frame++ % 4], label_.c_str());
                std::fflush(stderr);
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
        });
    }

    ~Spinner() {
        stop();
    }

    void complete(const std::string & label) {
        stop();
        if (animated_) {
            std::fprintf(stderr, "\r\033[2K");
        }
        std::fprintf(stderr, "%s✓%s %s\n", green(), reset(), label.c_str());
    }

    void fail(const std::string & label) {
        stop();
        if (animated_) {
            std::fprintf(stderr, "\r\033[2K");
        }
        std::fprintf(stderr, "%s✗%s %s\n", yellow(), reset(), label.c_str());
    }

private:
    void stop() {
        if (!animated_ || stopped_.exchange(true)) {
            return;
        }
        if (thread_.joinable()) {
            thread_.join();
        }
    }

    std::string label_;
    bool animated_;
    std::atomic<bool> stopped_{false};
    std::thread thread_;
};

struct CommonOptions {
    std::string model;
    std::string prompt;
    int tokens = default_tokens;
    int threads = default_threads;
};

void print_usage(FILE * stream) {
    std::fprintf(stream,
        "Juno compiles low-bit GGUF weights for Arm SME2.\n\n"
        "Usage:\n"
        "  juno inspect MODEL [--tensors]\n"
        "  juno run MODEL --prompt TEXT [--tokens N] [--threads N]\n"
        "  juno benchmark MODEL [--prompt TEXT] [--tokens N] [--threads N]\n"
        "  juno serve MODEL [--host HOST] [--port N] [--threads N] [--verbose]\n\n"
        "Commands:\n"
        "  inspect    Show tensor eligibility and fallback\n"
        "  run        Stream one response through Juno\n"
        "  benchmark  Compare Native and Juno in alternating order\n"
        "  serve      Start the OpenAI-compatible local API\n");
}

bool parse_positive(const char * text, int & value) {
    if (!text || *text == '\0') {
        return false;
    }
    char * end = nullptr;
    const long parsed = std::strtol(text, &end, 10);
    if (*end != '\0' || parsed <= 0 || parsed > 1000000) {
        return false;
    }
    value = static_cast<int>(parsed);
    return true;
}

bool parse_common(int argc, char ** argv, CommonOptions & options, bool require_prompt) {
    if (argc < 3) {
        return false;
    }
    options.model = argv[2];
    for (int index = 3; index < argc; ++index) {
        const std::string argument = argv[index];
        if (argument == "--prompt" && index + 1 < argc) {
            options.prompt = argv[++index];
        } else if (argument == "--tokens" && index + 1 < argc) {
            if (!parse_positive(argv[++index], options.tokens)) {
                return false;
            }
        } else if (argument == "--threads" && index + 1 < argc) {
            if (!parse_positive(argv[++index], options.threads)) {
                return false;
            }
        } else {
            return false;
        }
    }
    return !require_prompt || !options.prompt.empty();
}

std::string format_bytes(uint64_t bytes) {
    static const char * units[] = {"B", "KiB", "MiB", "GiB"};
    double value = static_cast<double>(bytes);
    size_t unit = 0;
    while (value >= 1024.0 && unit + 1 < std::size(units)) {
        value /= 1024.0;
        ++unit;
    }
    std::ostringstream output;
    output << std::fixed << std::setprecision(unit == 0 ? 0 : 1) << value << ' ' << units[unit];
    return output.str();
}

const char * tensor_status_name(juno_tensor_status status) {
    switch (status) {
        case JUNO_TENSOR_ELIGIBLE:
            return "eligible";
        case JUNO_TENSOR_FALLBACK:
            return "fallback";
        case JUNO_TENSOR_UNSUPPORTED:
            return "unsupported";
    }
    return "unknown";
}

std::string model_quantization(const std::string & path) {
    char buffer[128]{};
    return juno_model_quantization(path.c_str(), buffer, sizeof(buffer), nullptr) == 0
        ? std::string(buffer)
        : "Unknown";
}

int inspect_model(const std::string & path, bool tensors) {
    juno_model_inspection summary{};
    if (juno_model_inspect(path.c_str(), nullptr, 0, &summary) != 0) {
        std::fprintf(stderr, "Juno could not inspect %s.\n", path.c_str());
        return 1;
    }

    const std::string filename = std::filesystem::path(path).filename().string();
    std::cout << "Model          " << filename << '\n';
    std::cout << "Quantization   " << model_quantization(path) << '\n';
    std::cout << "Weights        " << format_bytes(summary.total_weight_bytes) << '\n';
    if (juno_sme2_available()) {
        std::cout << "Hardware       SME2 available, " << juno_sme_vector_length() * 8
                  << "-bit vector length\n";
    } else {
        std::cout << "Hardware       SME2 unavailable\n";
    }

    std::cout << "\nTensor execution\n";
    std::cout << "Eligible       " << summary.eligible_tensor_count << " tensors, "
              << format_bytes(summary.eligible_weight_bytes) << '\n';
    std::cout << "Fallback       " << summary.fallback_tensor_count << " tensors, "
              << format_bytes(summary.fallback_weight_bytes) << '\n';
    std::cout << "Unsupported    " << summary.unsupported_tensor_count << " tensors, "
              << format_bytes(summary.unsupported_weight_bytes) << '\n';

    if (summary.eligible_tensor_count > 0 && juno_sme2_available()) {
        std::cout << "\nJuno can accelerate this model.\n";
    } else if (summary.eligible_tensor_count > 0) {
        std::cout << "\nThis model has eligible tensors, but SME2 is unavailable.\n";
    } else {
        std::cout << "\nThis model has no tensors eligible for Juno.\n";
    }

    if (!tensors) {
        return 0;
    }

    std::vector<juno_tensor_info> report(summary.tensor_count);
    if (juno_model_inspect(path.c_str(), report.data(), report.size(), &summary) != 0) {
        std::fprintf(stderr, "Juno could not read the tensor directory.\n");
        return 1;
    }
    std::cout << "\nTensors\n";
    for (const juno_tensor_info & tensor : report) {
        std::cout << std::left << std::setw(44) << tensor.name << ' '
                  << std::setw(10) << tensor.type << ' '
                  << std::setw(11) << tensor_status_name(tensor.status) << ' '
                  << format_bytes(tensor.bytes) << '\n';
    }
    return 0;
}

int inspect_command(int argc, char ** argv) {
    if (argc < 3 || argc > 4) {
        print_usage(stderr);
        return 1;
    }
    const bool tensors = argc == 4 && std::strcmp(argv[3], "--tensors") == 0;
    if (argc == 4 && !tensors) {
        print_usage(stderr);
        return 1;
    }
    return inspect_model(argv[2], tensors);
}

int32_t write_token(const char * bytes, size_t size, void *) {
    if (size > 0 && std::fwrite(bytes, 1, size, stdout) != size) {
        return 1;
    }
    std::fflush(stdout);
    return 0;
}

std::string dispatch_summary(const juno_benchmark_result & result) {
    struct Entry {
        const char * name;
        uint64_t count;
    };
    const Entry entries[] = {
        {"Q2_K", result.q2_k_dispatch_count},
        {"IQ2_S", result.iq2_s_dispatch_count},
        {"IQ2_XS", result.iq2_xs_dispatch_count},
        {"IQ3_XXS", result.iq3_xxs_dispatch_count},
        {"IQ3_S", result.iq3_s_dispatch_count},
        {"IQ4_XS", result.iq4_xs_dispatch_count},
    };
    std::ostringstream output;
    bool first = true;
    for (const Entry & entry : entries) {
        if (entry.count == 0) {
            continue;
        }
        if (!first) {
            output << ", ";
        }
        output << entry.name << ' ' << entry.count;
        first = false;
    }
    return output.str();
}

int run_command(int argc, char ** argv) {
    CommonOptions options;
    if (!parse_common(argc, argv, options, true)) {
        print_usage(stderr);
        return 1;
    }

    setenv("GGML_JUNO_QUIET", "1", 1);
    Spinner loading("Loading model and preparing Juno weights");
    juno_model * model = juno_model_load(options.model.c_str(), 1);
    if (!model) {
        loading.fail("Model load failed");
        return 1;
    }
    loading.complete("Model ready");

    juno_benchmark_result result{};
    const int status = juno_model_generate_stream(
        model, options.prompt.c_str(), options.tokens, options.threads, write_token, nullptr, &result);
    juno_model_free(model);
    if (status != 0) {
        std::fprintf(stderr, "\nJuno generation failed with status %d.\n", status);
        return 1;
    }
    std::fputc('\n', stdout);
    std::fflush(stdout);

    const std::string dispatches = dispatch_summary(result);
    if (result.dispatch_count > 0) {
        std::fprintf(stderr, "%sJuno%s: SME2 executed %s\n", green(), reset(), dispatches.c_str());
    } else {
        std::fprintf(stderr, "%sJuno%s: no SME2 dispatch, existing CPU path used\n",
            yellow(), reset());
    }
    std::fprintf(stderr, "%d tokens in %.2f s, %.1f t/s\n",
        result.generated_tokens, result.elapsed_seconds, result.tokens_per_second);
    return 0;
}

struct BenchmarkSample {
    bool accelerated;
    juno_benchmark_result result;
    std::string output;
};

bool run_benchmark_pass(
    const CommonOptions & options,
    bool accelerated,
    int pass,
    BenchmarkSample & sample) {
    const std::string engine = accelerated ? "Juno" : "Native";
    Spinner loading(std::to_string(pass) + "/4 " + engine);
    juno_model * model = juno_model_load(options.model.c_str(), accelerated ? 1 : 0);
    if (!model) {
        loading.fail(engine + " model load failed");
        return false;
    }

    const size_t output_capacity = std::max<size_t>(65536, static_cast<size_t>(options.tokens) * 16 + 1);
    std::vector<char> output(output_capacity);
    juno_benchmark_result warmup{};
    if (juno_model_benchmark(
            model, options.prompt.c_str(), warmup_tokens, options.threads,
            output.data(), output.size(), &warmup) != 0) {
        juno_model_free(model);
        loading.fail(engine + " warm-up failed");
        return false;
    }

    output.assign(output.size(), 0);
    sample = {};
    sample.accelerated = accelerated;
    const int status = juno_model_benchmark(
        model, options.prompt.c_str(), options.tokens, options.threads,
        output.data(), output.size(), &sample.result);
    juno_model_free(model);
    if (status != 0) {
        loading.fail(engine + " benchmark failed");
        return false;
    }
    sample.output.assign(output.data(), sample.result.output_bytes);
    std::ostringstream complete;
    complete << engine << ' ' << std::fixed << std::setprecision(1)
             << sample.result.tokens_per_second << " t/s";
    loading.complete(complete.str());
    return true;
}

double mean(const std::vector<double> & values) {
    double total = 0;
    for (double value : values) {
        total += value;
    }
    return total / values.size();
}

double relative_range(const std::vector<double> & values) {
    const auto limits = std::minmax_element(values.begin(), values.end());
    const double average = mean(values);
    return average > 0 ? (*limits.second - *limits.first) / average : 0;
}

std::string change(double native, double juno) {
    const double relative = native != 0 ? (juno / native - 1.0) * 100.0 : 0;
    std::ostringstream output;
    output << (relative >= 0 ? "+" : "") << std::fixed << std::setprecision(1) << relative << '%';
    return output.str();
}

int benchmark_command(int argc, char ** argv) {
    CommonOptions options;
    if (!parse_common(argc, argv, options, false)) {
        print_usage(stderr);
        return 1;
    }
    if (options.prompt.empty()) {
        options.prompt = benchmark_prompt;
    }
    setenv("GGML_JUNO_QUIET", "1", 1);

    std::fprintf(stderr, "Benchmarking %s\n%d generated tokens, %d threads\nOrder: Native, Juno, Juno, Native\n\n",
        std::filesystem::path(options.model).filename().c_str(), options.tokens, options.threads);

    const bool plan[] = {false, true, true, false};
    std::vector<BenchmarkSample> samples(4);
    for (int index = 0; index < 4; ++index) {
        if (!run_benchmark_pass(options, plan[index], index + 1, samples[index])) {
            return 1;
        }
    }

    std::vector<double> native_rates;
    std::vector<double> native_times;
    std::vector<double> juno_rates;
    std::vector<double> juno_times;
    uint64_t juno_dispatches = 0;
    uint64_t native_dispatches = 0;
    for (const BenchmarkSample & sample : samples) {
        if (sample.accelerated) {
            juno_rates.push_back(sample.result.tokens_per_second);
            juno_times.push_back(sample.result.elapsed_seconds);
            juno_dispatches += sample.result.dispatch_count;
        } else {
            native_rates.push_back(sample.result.tokens_per_second);
            native_times.push_back(sample.result.elapsed_seconds);
            native_dispatches += sample.result.dispatch_count;
        }
    }

    const double native_rate = mean(native_rates);
    const double juno_rate = mean(juno_rates);
    const double native_time = mean(native_times);
    const double juno_time = mean(juno_times);
    const bool outputs_match = std::all_of(samples.begin() + 1, samples.end(), [&](const auto & sample) {
        return sample.output == samples.front().output;
    });
    const bool stable = relative_range(native_rates) <= 0.10 && relative_range(juno_rates) <= 0.10;
    const bool dispatch_verified = native_dispatches == 0 && juno_dispatches > 0;

    std::cout << "\n" << std::left << std::setw(22) << ""
              << std::right << std::setw(14) << "Native"
              << std::setw(14) << "Juno"
              << std::setw(12) << "Change" << '\n';
    std::cout << std::left << std::setw(22) << "Decode throughput"
              << std::right << std::setw(11) << std::fixed << std::setprecision(2) << native_rate << " t/s"
              << std::setw(11) << juno_rate << " t/s"
              << std::setw(12) << change(native_rate, juno_rate) << '\n';
    std::cout << std::left << std::setw(22) << "Decode time"
              << std::right << std::setw(11) << native_time << " s"
              << std::setw(11) << juno_time << " s"
              << std::setw(12) << change(native_time, juno_time) << '\n';
    std::cout << std::left << std::setw(22) << "SME2 dispatches"
              << std::right << std::setw(14) << native_dispatches
              << std::setw(14) << juno_dispatches << '\n';

    std::cout << "\nExact output match   " << (outputs_match ? "Yes" : "No") << '\n';
    std::cout << "SME2 dispatch        " << (dispatch_verified ? "Verified" : "Not verified") << '\n';
    std::cout << "Measurements agree   " << (stable ? "Yes" : "No") << '\n';
    return outputs_match && stable && dispatch_verified ? 0 : 2;
}

void configure_juno_environment() {
    const char * names[] = {
        "GGML_JUNO_Q2_K",
        "GGML_JUNO_IQ2_S",
        "GGML_JUNO_IQ2_XS",
        "GGML_JUNO_IQ3_XXS",
        "GGML_JUNO_IQ3_S",
        "GGML_JUNO_IQ4_XS",
        "GGML_JUNO_RECEIPT",
        "GGML_JUNO_RELEASE_SOURCE_PAGES",
        "GGML_JUNO_QUIET",
    };
    for (const char * name : names) {
        setenv(name, "1", 1);
    }
}

std::filesystem::path executable_path(const char * invocation) {
#if defined(__APPLE__)
    uint32_t size = 0;
    _NSGetExecutablePath(nullptr, &size);
    std::vector<char> buffer(size);
    if (_NSGetExecutablePath(buffer.data(), &size) == 0) {
        return std::filesystem::path(buffer.data());
    }
#elif defined(__linux__)
    std::vector<char> buffer(4096);
    const ssize_t size = readlink("/proc/self/exe", buffer.data(), buffer.size() - 1);
    if (size > 0) {
        buffer[static_cast<size_t>(size)] = '\0';
        return std::filesystem::path(buffer.data());
    }
#endif
    std::error_code error;
    std::filesystem::path executable = std::filesystem::absolute(invocation, error);
    if (!error) {
        executable = std::filesystem::weakly_canonical(executable, error);
    }
    if (error) {
        executable = invocation;
    }
    return executable;
}

std::filesystem::path sibling_server(const char * invocation) {
    std::error_code error;
    std::filesystem::path executable = std::filesystem::weakly_canonical(
        executable_path(invocation), error);
    if (error) {
        executable = executable_path(invocation);
    }
    return executable.parent_path() / "llama-server";
}

volatile sig_atomic_t server_child = -1;
volatile sig_atomic_t stop_requested = 0;

void forward_signal(int signal) {
    stop_requested = 1;
    if (server_child > 0) {
        kill(static_cast<pid_t>(server_child), signal);
    }
}

std::string clock_time() {
    const std::time_t now = std::time(nullptr);
    std::tm value{};
    localtime_r(&now, &value);
    char buffer[16];
    std::strftime(buffer, sizeof(buffer), "%H:%M:%S", &value);
    return buffer;
}

bool contains_failure(const std::string & line) {
    return line.find("error") != std::string::npos || line.find("failed") != std::string::npos ||
        line.find("warning") != std::string::npos;
}

void print_server_line(const std::string & line, bool verbose) {
    if (verbose) {
        std::fputs(line.c_str(), stderr);
        return;
    }
    const size_t request = line.find("done request:");
    if (request != std::string::npos) {
        std::fprintf(stderr, "%s  %s", clock_time().c_str(), line.c_str() + request + 14);
        return;
    }
    if (line.find("compute: executed Juno") != std::string::npos) {
        std::fprintf(stderr, "%s✓%s SME2 dispatch verified\n", green(), reset());
        return;
    }
    if (line.find("print_timing:") != std::string::npos &&
        line.find("prompt eval time") == std::string::npos && line.find("eval time") != std::string::npos) {
        const size_t timing = line.find("eval time");
        std::fprintf(stderr, "%s  generation %s", clock_time().c_str(), line.c_str() + timing + 10);
        return;
    }
    if (contains_failure(line)) {
        std::fputs(line.c_str(), stderr);
    }
}

int serve_command(int argc, char ** argv, const char * invocation) {
    if (argc < 3) {
        print_usage(stderr);
        return 1;
    }
    std::string model = argv[2];
    std::string host = "127.0.0.1";
    int port = 8080;
    int threads = default_threads;
    bool verbose = false;
    stop_requested = 0;
    for (int index = 3; index < argc; ++index) {
        const std::string argument = argv[index];
        if (argument == "--host" && index + 1 < argc) {
            host = argv[++index];
        } else if (argument == "--port" && index + 1 < argc) {
            if (!parse_positive(argv[++index], port) || port > 65535) {
                return 1;
            }
        } else if (argument == "--threads" && index + 1 < argc) {
            if (!parse_positive(argv[++index], threads)) {
                return 1;
            }
        } else if (argument == "--verbose") {
            verbose = true;
        } else {
            print_usage(stderr);
            return 1;
        }
    }

    juno_model_inspection inspection{};
    if (juno_model_inspect(model.c_str(), nullptr, 0, &inspection) != 0) {
        std::fprintf(stderr, "Juno could not inspect %s.\n", model.c_str());
        return 1;
    }
    if (!juno_sme2_available()) {
        std::fprintf(stderr, "SME2 is unavailable on this system.\n");
        return 1;
    }
    if (inspection.eligible_tensor_count == 0) {
        std::fprintf(stderr, "This model has no tensors eligible for Juno.\n");
        return 1;
    }

    const std::filesystem::path server = sibling_server(invocation);
    if (access(server.c_str(), X_OK) != 0) {
        std::fprintf(stderr, "Juno could not find llama-server beside the juno executable.\n");
        return 1;
    }

    int output_pipe[2];
    if (pipe(output_pipe) != 0) {
        std::perror("pipe");
        return 1;
    }

    configure_juno_environment();
    std::vector<std::string> arguments = {
        server.string(), "-m", model, "-t", std::to_string(threads), "-tb", std::to_string(threads),
        "--host", host, "--port", std::to_string(port), "-np", "1", "--metrics", "--no-ui",
        "--cors-origins", "localhost", "--no-cors-credentials", "-lv", "4", "--log-colors", "off",
    };
    std::vector<char *> raw_arguments;
    for (std::string & argument : arguments) {
        raw_arguments.push_back(argument.data());
    }
    raw_arguments.push_back(nullptr);

    const pid_t child = fork();
    if (child < 0) {
        std::perror("fork");
        close(output_pipe[0]);
        close(output_pipe[1]);
        return 1;
    }
    if (child == 0) {
        close(output_pipe[0]);
        dup2(output_pipe[1], STDOUT_FILENO);
        dup2(output_pipe[1], STDERR_FILENO);
        close(output_pipe[1]);
        execv(server.c_str(), raw_arguments.data());
        _exit(127);
    }

    server_child = child;
    close(output_pipe[1]);
    std::signal(SIGINT, forward_signal);
    std::signal(SIGTERM, forward_signal);

    Spinner starting("Loading model and starting server");
    bool ready = false;
    bool dispatch_verified = false;
    FILE * output = fdopen(output_pipe[0], "r");
    char * line_buffer = nullptr;
    size_t line_capacity = 0;
    while (output && getline(&line_buffer, &line_capacity, output) >= 0) {
        const std::string line(line_buffer);
        if (line.find("compute: executed Juno") != std::string::npos) {
            dispatch_verified = true;
            if (ready) {
                print_server_line(line, verbose);
            }
            continue;
        }
        if (!ready && line.find("listening on http://") != std::string::npos) {
            ready = true;
            starting.complete("Server ready");
            std::fprintf(stderr,
                "\nJuno serve\n\nModel       %s\nExecution   %s\nEndpoint    http://%s:%d/v1\nStatus      Ready\n\n%sPress Ctrl+C to stop.%s\n\n",
                std::filesystem::path(model).filename().c_str(),
                dispatch_verified ? "SME2 dispatch verified" : "SME2 enabled, awaiting dispatch",
                host.c_str(), port, dim(), reset());
            continue;
        }
        if (!ready && verbose) {
            std::fputs(line.c_str(), stderr);
        } else if (ready || contains_failure(line)) {
            print_server_line(line, verbose);
        }
    }
    std::free(line_buffer);
    if (output) {
        std::fclose(output);
    }

    int status = 0;
    waitpid(child, &status, 0);
    server_child = -1;
    if (!ready) {
        starting.fail("Server failed to start");
    }
    if (stop_requested) {
        return 0;
    }
    if (WIFEXITED(status)) {
        return WEXITSTATUS(status);
    }
    if (WIFSIGNALED(status) && WTERMSIG(status) == SIGINT) {
        return 0;
    }
    return 1;
}

}

int main(int argc, char ** argv) {
    if (argc < 2) {
        print_usage(stderr);
        return 1;
    }
    const std::string command = argv[1];
    if (command == "--help" || command == "-h" || command == "help") {
        print_usage(stdout);
        return 0;
    }
    if (command == "inspect") {
        return inspect_command(argc, argv);
    }
    if (command == "run") {
        return run_command(argc, argv);
    }
    if (command == "benchmark") {
        return benchmark_command(argc, argv);
    }
    if (command == "serve") {
        return serve_command(argc, argv, argv[0]);
    }
    std::fprintf(stderr, "Unknown command: %s\n\n", command.c_str());
    print_usage(stderr);
    return 1;
}
