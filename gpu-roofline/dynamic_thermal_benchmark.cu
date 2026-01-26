#include <iostream>
#include <vector>
#include <thread>
#include <chrono>
#include <atomic>
#include <fstream>
#include <string>
#include <cstring>
#include <cuda_runtime.h>
#include <nvml.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <errno.h>
#include <iomanip>
#include <sstream>
#include <omp.h>
#include <mutex>

// --- Configuration ---
#define BLOCK_SIZE 256
#define NUM_BLOCKS_PER_SM 8  // Same as run_constant_ai_tflops.cu

// --- Kernel Implementation ---
// AI = FLOPs / Bytes.
// Bytes transferred per thread = 4 (Read) + 4 (Write) = 8 Bytes.
// FLOPs per iteration = 2 (FMA).
// AI = (ITERS * 2) / 8  =>  ITERS = AI * 4
template <int AI>
__global__ void roofline_kernel(float* __restrict__ data, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    float acc = 0.0f;
    float reg_a = 1.00001f; // Slightly >1 to prevent underflow/optimization issues
    
    constexpr int ITERS = AI * 4; 

    for (int i = tid; i < n; i += stride) {
        float val = data[i];
        #pragma unroll
        for (int j = 0; j < ITERS; ++j) {
            val = fmaf(val, reg_a, acc);
        }
        data[i] = val;
    }
}

// Helper to launch kernel based on user selection
void run_kernel(int ai_level, float* d_data, int n, int grid_size, cudaStream_t stream) {
    switch (ai_level) {
        case 1:   roofline_kernel<1>  <<<grid_size, BLOCK_SIZE, 0, stream>>>(d_data, n); break;
        case 10:  roofline_kernel<10> <<<grid_size, BLOCK_SIZE, 0, stream>>>(d_data, n); break;
        case 20:  roofline_kernel<20> <<<grid_size, BLOCK_SIZE, 0, stream>>>(d_data, n); break;
        case 25:  roofline_kernel<25> <<<grid_size, BLOCK_SIZE, 0, stream>>>(d_data, n); break;
        case 30:  roofline_kernel<30> <<<grid_size, BLOCK_SIZE, 0, stream>>>(d_data, n); break;
        case 40:  roofline_kernel<40> <<<grid_size, BLOCK_SIZE, 0, stream>>>(d_data, n); break;
        case 50:  roofline_kernel<50> <<<grid_size, BLOCK_SIZE, 0, stream>>>(d_data, n); break;
        case 60:  roofline_kernel<60> <<<grid_size, BLOCK_SIZE, 0, stream>>>(d_data, n); break;
        case 70:  roofline_kernel<70> <<<grid_size, BLOCK_SIZE, 0, stream>>>(d_data, n); break;
        case 80:  roofline_kernel<80> <<<grid_size, BLOCK_SIZE, 0, stream>>>(d_data, n); break;
        case 90:  roofline_kernel<90> <<<grid_size, BLOCK_SIZE, 0, stream>>>(d_data, n); break;
        case 100: roofline_kernel<100><<<grid_size, BLOCK_SIZE, 0, stream>>>(d_data, n); break;
        case 120: roofline_kernel<120><<<grid_size, BLOCK_SIZE, 0, stream>>>(d_data, n); break;
        case 150: roofline_kernel<150><<<grid_size, BLOCK_SIZE, 0, stream>>>(d_data, n); break;
        case 170: roofline_kernel<170><<<grid_size, BLOCK_SIZE, 0, stream>>>(d_data, n); break;
        case 200: roofline_kernel<200><<<grid_size, BLOCK_SIZE, 0, stream>>>(d_data, n); break;
        default: 
            std::cerr << "Error: AI level " << ai_level << " is not supported in this build.\n"; 
            exit(1);
    }
}

// --- Monitoring ---
struct GpuMetric {
    int gpu_id;
    long long timestamp;
    unsigned int clock_mhz;
    unsigned int temp_c;
    unsigned int power_mw;
};

std::atomic<bool> keep_monitoring(true);
std::vector<GpuMetric> all_metrics;
std::mutex metrics_mutex;

void monitor_thread(int gpu_id, nvmlDevice_t nvml_device) {
    std::vector<GpuMetric> local_metrics;
    local_metrics.reserve(200000);
    
    while (keep_monitoring) {
        unsigned int clock = 0, temp = 0, power = 0;
        nvmlDeviceGetClockInfo(nvml_device, NVML_CLOCK_SM, &clock);
        nvmlDeviceGetTemperature(nvml_device, NVML_TEMPERATURE_GPU, &temp);
        nvmlDeviceGetPowerUsage(nvml_device, &power);

        auto now = std::chrono::system_clock::now();
        auto duration_since_epoch = now.time_since_epoch();
        long long us = std::chrono::duration_cast<std::chrono::microseconds>(duration_since_epoch).count();

        local_metrics.push_back({gpu_id, us, clock, temp, power});
        
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    
    // Copy local metrics to global vector with mutex
    std::lock_guard<std::mutex> lock(metrics_mutex);
    all_metrics.insert(all_metrics.end(), local_metrics.begin(), local_metrics.end());
}

// --- Utils ---
void checkCuda(cudaError_t result, const char* msg) {
    if (result != cudaSuccess) {
        std::cerr << "CUDA Error: " << msg << " - " << cudaGetErrorString(result) << std::endl;
        exit(1);
    }
}

void set_frequency(nvmlDevice_t nvml_device, unsigned int freq_mhz) {
    nvmlReturn_t ret = nvmlDeviceSetGpuLockedClocks(nvml_device, freq_mhz, freq_mhz);
    if (ret != NVML_SUCCESS) {
        std::cerr << "Warning: Failed to set clock to " << freq_mhz << " MHz: " << nvmlErrorString(ret) << std::endl;
    }
}

void reset_frequency(nvmlDevice_t nvml_device) {
    nvmlReturn_t ret = nvmlDeviceResetGpuLockedClocks(nvml_device);
    if (ret != NVML_SUCCESS) {
        std::cerr << "Warning: Failed to reset clock: " << nvmlErrorString(ret) << std::endl;
    }
}

void run_workload_for_duration(int ai, float* d_data, int n, int grid_size, int duration_ms, cudaStream_t stream) {
    auto start = std::chrono::steady_clock::now();
    while (std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count() < duration_ms) {
        run_kernel(ai, d_data, n, grid_size, stream);
        cudaStreamSynchronize(stream); 
    }
}

// Helper function to create directory if it doesn't exist
bool create_directory_if_not_exists(const std::string& path) {
    struct stat info;
    if (stat(path.c_str(), &info) != 0) {
        // Directory doesn't exist, try to create it
        // Create parent directories recursively
        size_t pos = 0;
        std::string current_path;
        while ((pos = path.find('/', pos + 1)) != std::string::npos) {
            current_path = path.substr(0, pos);
            if (stat(current_path.c_str(), &info) != 0) {
                if (mkdir(current_path.c_str(), 0755) != 0 && errno != EEXIST) {
                    return false;
                }
            }
        }
        // Create the final directory
        if (mkdir(path.c_str(), 0755) != 0 && errno != EEXIST) {
            return false;
        }
    } else if (!(info.st_mode & S_IFDIR)) {
        // Path exists but is not a directory
        return false;
    }
    return true;
}

// Generate timestamp string
std::string get_timestamp_string() {
    auto now = std::chrono::system_clock::now();
    auto time_t = std::chrono::system_clock::to_time_t(now);
    std::stringstream ss;
    ss << std::put_time(std::localtime(&time_t), "%Y%m%d_%H%M%S");
    return ss.str();
}

// --- Argument Parsing ---
struct Args {
    int ai = 10;
    int warmup_sec = 60;
    int throttle_freq = 1000;
    int throttle_ms = 50;
    int run_ms = 1000;
    int reps = 5;
};

void print_help(const char* prog_name) {
    std::cout << "Usage: " << prog_name << " [OPTIONS]\n"
              << "Options:\n"
              << "  --ai <int>           Arithmetic Intensity (1, 10, 20, 25, 30, 40, 50, 60, 70, 80, 90, 100, 120, 150, 170, 200). Default: 10\n"
              << "  --warmup <int>       Warmup duration in seconds. Default: 60\n"
              << "  --freq <int>         Target GPU Frequency (MHz) during throttle. Default: 1000\n"
              << "  --throttle-ms <int>  Duration to throttle frequency (ms). Default: 50\n"
              << "  --run-ms <int>       Duration of standard run (ms). Default: 1000\n"
              << "  --reps <int>         Number of throttle/run repetitions. Default: 5\n"
              << "  --help               Show this help message\n";
}

Args parse_args(int argc, char** argv) {
    Args args;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--ai") == 0 && i + 1 < argc) {
            args.ai = std::stoi(argv[++i]);
        } else if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) {
            args.warmup_sec = std::stoi(argv[++i]);
        } else if (strcmp(argv[i], "--freq") == 0 && i + 1 < argc) {
            args.throttle_freq = std::stoi(argv[++i]);
        } else if (strcmp(argv[i], "--throttle-ms") == 0 && i + 1 < argc) {
            args.throttle_ms = std::stoi(argv[++i]);
        } else if (strcmp(argv[i], "--run-ms") == 0 && i + 1 < argc) {
            args.run_ms = std::stoi(argv[++i]);
        } else if (strcmp(argv[i], "--reps") == 0 && i + 1 < argc) {
            args.reps = std::stoi(argv[++i]);
        } else if (strcmp(argv[i], "--help") == 0) {
            print_help(argv[0]);
            exit(0);
        } else {
            std::cerr << "Unknown or incomplete argument: " << argv[i] << "\n";
            print_help(argv[0]);
            exit(1);
        }
    }
    return args;
}

int main(int argc, char** argv) {
    Args args = parse_args(argc, argv);

    // 1. Initialize NVML
    nvmlReturn_t nvml_res = nvmlInit();
    if (nvml_res != NVML_SUCCESS) {
        std::cerr << "NVML Init Failed: " << nvmlErrorString(nvml_res) << "\nEnsure you have root/admin rights if setting clocks.\n";
        return 1;
    }

    // 2. Get number of CUDA devices
    int nDevices;
    checkCuda(cudaGetDeviceCount(&nDevices), "GetDeviceCount");

    std::cout << "--- Benchmark Configuration ---\n"
              << "AI Level      : " << args.ai << " FLOPs/Byte\n"
              << "Warmup        : " << args.warmup_sec << " s\n"
              << "Throttle Freq : " << args.throttle_freq << " MHz\n"
              << "Throttle Time : " << args.throttle_ms << " ms\n"
              << "Run Time      : " << args.run_ms << " ms\n"
              << "Repetitions   : " << args.reps << "\n"
              << "GPUs          : " << nDevices << "\n"
              << "-------------------------------\n";

    // 3. Run on all GPUs using OpenMP
    std::vector<std::thread> monitor_threads(nDevices);
    
#pragma omp parallel num_threads(nDevices)
    {
        int deviceId = omp_get_thread_num();
        checkCuda(cudaSetDevice(deviceId), "SetDevice");
        
#pragma omp barrier
        
        // Get device properties
        cudaDeviceProp prop;
        checkCuda(cudaGetDeviceProperties(&prop, deviceId), "GetDeviceProperties");
        
        // Calculate data size based on SM count (same as run_constant_ai_tflops.cu)
        int blockCount = prop.multiProcessorCount * NUM_BLOCKS_PER_SM;
        size_t data_len = (size_t)blockCount * BLOCK_SIZE * 4000;  // M=4000 like constant benchmark
        
        // Get NVML device handle
        nvmlDevice_t nvml_device;
        nvmlReturn_t ret = nvmlDeviceGetHandleByIndex(deviceId, &nvml_device);
        if (ret != NVML_SUCCESS) {
            std::cerr << "GPU " << deviceId << ": NVML GetHandle Failed: " << nvmlErrorString(ret) << std::endl;
            exit(1);
        }
        
        // Allocate memory
        float *d_data;
        checkCuda(cudaMalloc(&d_data, data_len * sizeof(float)), "Alloc");
        checkCuda(cudaMemset(d_data, 0, data_len * sizeof(float)), "Memset");
        
        cudaStream_t stream;
        cudaStreamCreate(&stream);
        
#pragma omp barrier
        
        // Start monitoring thread for this GPU
        monitor_threads[deviceId] = std::thread(monitor_thread, deviceId, nvml_device);
        
        // Warmup
        if (deviceId == 0) {
            std::cout << "Phase: Warmup..." << std::endl;
        }
        run_workload_for_duration(args.ai, d_data, data_len, blockCount, args.warmup_sec * 1000, stream);
        
#pragma omp barrier
        
        // Main Loop
        for (int i = 0; i < args.reps; ++i) {
            if (deviceId == 0) {
                std::cout << "Repetition " << i + 1 << "/" << args.reps << std::endl;
            }
            
            // a. Throttle
            set_frequency(nvml_device, args.throttle_freq);
            run_workload_for_duration(args.ai, d_data, data_len, blockCount, args.throttle_ms, stream);
            
            // b. Reset and Run
            reset_frequency(nvml_device);
            run_workload_for_duration(args.ai, d_data, data_len, blockCount, args.run_ms, stream);
        }
        
        // Cleanup
        cudaFree(d_data);
        cudaStreamDestroy(stream);
    }
    
    // Stop all monitoring threads
    keep_monitoring = false;
    for (auto& t : monitor_threads) {
        if (t.joinable()) {
            t.join();
        }
    }
    
    nvmlShutdown();

    // Save Metrics
    std::string output_dir = "../../../data/logs/thermal_soaking";
    if (!create_directory_if_not_exists(output_dir)) {
        std::cerr << "Warning: Failed to create output directory: " << output_dir << std::endl;
        std::cerr << "Saving to current directory instead." << std::endl;
        output_dir = ".";
    }

    // Generate filename with parameters and timestamp
    std::string timestamp = get_timestamp_string();
    std::stringstream filename_ss;
    filename_ss << output_dir << "/dynamic_thermal_benchmark_ai" << args.ai 
                 << "_freq" << args.throttle_freq 
                 << "_throttle" << args.throttle_ms << "ms"
                 << "_warmup" << args.warmup_sec << "s_"
                 << timestamp << ".csv";
    std::string filename = filename_ss.str();
    
    std::ofstream csv(filename);
    if (!csv.is_open()) {
        std::cerr << "Error: Failed to open output file: " << filename << std::endl;
        return 1;
    }
    
    csv << "GPU_ID,Time_us,Clock_MHz,Temp_C,Power_mW\n";
    for (const auto& m : all_metrics) {
        csv << m.gpu_id << "," << m.timestamp << "," << m.clock_mhz << "," << m.temp_c << "," << m.power_mw << "\n";
    }
    csv.close();
    
    std::cout << "Finished. Log saved to " << filename << std::endl;

    return 0;
}

