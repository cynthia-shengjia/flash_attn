import pycuda.autoinit      
import pycuda.driver as cuda      
from pycuda.compiler import SourceModule      
import numpy as np      
import torch    
import torch.cuda.nvtx as nvtx  
  
  
def load_cuda_kernel(filename):      
    with open(filename, 'r') as f:      
        return f.read()  
  
  
def verify_correctness(C_result, C_ref, name):  
    """验证正确性"""  
    abs_diff = np.abs(C_result - C_ref)  
    l2_error = np.linalg.norm(C_result - C_ref) / np.linalg.norm(C_ref)  
      
    print(f"\n{name}:")  
    print(f"  L2 Error: {l2_error:.6e}")  
    print(f"  Max Abs Error: {np.max(abs_diff):.6e}")  
      
    if l2_error < 1e-3:  
        print(f"  ✅ PASSED")  
        return True  
    else:  
        print(f"  ❌ FAILED")  
        return False  

def benchmark_cuda_kernel(
    kernel_file,
    kernel_name, 
    A_gpu, B_gpu, C_gpu, 
    M, K, N,
    grid, block,
    warmup=10, 
    iterations=100,
    nvtx_prefix="CUDA"
):
    """
    通用的 CUDA kernel benchmark 函数
    
    Args:
        kernel_file: CUDA kernel 文件路径
        kernel_name: kernel 函数名称
        A_gpu, B_gpu, C_gpu: GPU 内存指针
        M, K, N: 矩阵维度
        grid: grid 配置 (tuple)
        block: block 配置 (tuple)
        warmup: 预热次数
        iterations: 测试迭代次数
        nvtx_prefix: NVTX 标记前缀
    
    Returns:
        times: 时间数组 (ms)
        C_result: 结果矩阵
    """
    
    # 编译 kernel
    kernel_code = load_cuda_kernel(kernel_file)
    mod = SourceModule(kernel_code, arch='sm_86', options=['-use_fast_math'])
    kernel_func = mod.get_function(kernel_name)
    
    C_zero = np.zeros((M, N), dtype=np.float32)
    
    # Warmup
    with nvtx.range(f"Warmup_{nvtx_prefix}"):
        for _ in range(warmup):
            cuda.memcpy_htod(C_gpu, C_zero)
            kernel_func(
                A_gpu, B_gpu, C_gpu, 
                np.int32(M), np.int32(K), np.int32(N), 
                block=block, grid=grid
            )
        cuda.Context.synchronize()
    
    # Benchmark
    times = []
    with nvtx.range(f"Benchmark_{nvtx_prefix}"):
        for _ in range(iterations):
            cuda.memcpy_htod(C_gpu, C_zero)
            start, end = cuda.Event(), cuda.Event()
            start.record()
            kernel_func(
                A_gpu, B_gpu, C_gpu, 
                np.int32(M), np.int32(K), np.int32(N), 
                block=block, grid=grid
            )
            end.record()
            end.synchronize()
            times.append(start.time_till(end))
    
    # 获取结果
    C_result = np.zeros((M, N), dtype=np.float32)
    cuda.memcpy_dtoh(C_result, C_gpu)
    
    return np.array(times), C_result

def benchmark_naive(A_gpu, B_gpu, C_gpu, M, K, N, warmup=10, iterations=100):
    """Benchmark Naive SGEMM"""
    block = (16, 16, 1)
    grid = ((N + block[0] - 1) // block[0], (M + block[1] - 1) // block[1])
    
    return benchmark_cuda_kernel(
        kernel_file='./cuda_kernel/sgemm_native.cu',
        kernel_name='sgemm_native',
        A_gpu=A_gpu, B_gpu=B_gpu, C_gpu=C_gpu,
        M=M, K=K, N=N,
        grid=grid, block=block,
        warmup=warmup, iterations=iterations,
        nvtx_prefix="Naive"
    )

def benchmark_tiled_v0(A_gpu, B_gpu, C_gpu, M, K, N, warmup=10, iterations=100):
    """Benchmark Tiled SGEMM V0"""
    Br, Bc = 128, 128
    TM, TN = 8, 8
    block_c = (Bc + TN - 1) // TN
    block_r = (Br + TM - 1) // TM
    
    grid = ((N + Bc - 1) // Bc, (M + Br - 1) // Br)
    block = (block_c, block_r, 1)
    
    return benchmark_cuda_kernel(
        kernel_file='./cuda_kernel/sgemm_tiled.cu',
        kernel_name='sgemm_tiled_v0',
        A_gpu=A_gpu, B_gpu=B_gpu, C_gpu=C_gpu,
        M=M, K=K, N=N,
        grid=grid, block=block,
        warmup=warmup, iterations=iterations,
        nvtx_prefix="Tiled_V0"
    )

def benchmark_tiled_v1(A_gpu, B_gpu, C_gpu, M, K, N, warmup=10, iterations=100):
    """Benchmark Tiled SGEMM V1"""
    Br, Bc = 128, 128
    TM, TN = 8, 8
    block_c = (Bc + TN - 1) // TN
    block_r = (Br + TM - 1) // TM
    
    grid = ((N + Bc - 1) // Bc, (M + Br - 1) // Br)
    block = (block_c, block_r, 1)
    
    return benchmark_cuda_kernel(
        kernel_file='./cuda_kernel/sgemm_tiled.cu',
        kernel_name='sgemm_tiled_v1',
        A_gpu=A_gpu, B_gpu=B_gpu, C_gpu=C_gpu,
        M=M, K=K, N=N,
        grid=grid, block=block,
        warmup=warmup, iterations=iterations,
        nvtx_prefix="Tiled_V1"
    )



def benchmark_tiled_v_vector_load(A_gpu, B_gpu, C_gpu, M, K, N, warmup=10, iterations=100):
    """Benchmark Tiled SGEMM V1"""
    Br, Bc = 128, 128
    TM, TN = 8, 8
    block_c = (Bc + TN - 1) // TN
    block_r = (Br + TM - 1) // TM
    
    grid = ((N + Bc - 1) // Bc, (M + Br - 1) // Br)
    block = (block_c, block_r, 1)
    
    return benchmark_cuda_kernel(
        kernel_file='./cuda_kernel/sgemm_tiled.cu',
        kernel_name='sgemm_tiled_v_vector_load',
        A_gpu=A_gpu, B_gpu=B_gpu, C_gpu=C_gpu,
        M=M, K=K, N=N,
        grid=grid, block=block,
        warmup=warmup, iterations=iterations,
        nvtx_prefix="Tiled_V_Vector_Load"
    )





def benchmark_pytorch(A_torch, B_torch, warmup=10, iterations=100):
    """Benchmark PyTorch matmul"""
    
    # Warmup
    with nvtx.range("Warmup_PyTorch"):
        for _ in range(warmup):
            _ = torch.matmul(A_torch, B_torch)
        torch.cuda.synchronize()
    
    # Benchmark
    times = []
    with nvtx.range("Benchmark_PyTorch"):
        for _ in range(iterations):
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
            C_torch = torch.matmul(A_torch, B_torch)
            end_event.record()
            torch.cuda.synchronize()
            times.append(start_event.elapsed_time(end_event))
    
    return np.array(times), C_torch.cpu().numpy()

def print_performance_stats(name, times, M, N, K):
    """打印性能统计信息"""
    gflops = 2*M*N*K / (times.mean()*1e-3) / 1e9
    print(f"\n📊 {name}:")
    print(f"  Mean:   {times.mean():.3f} ms")
    print(f"  Median: {np.median(times):.3f} ms")
    print(f"  Min:    {times.min():.3f} ms")
    print(f"  Max:    {times.max():.3f} ms")
    print(f"  Std:    {times.std():.3f} ms")
    print(f"  GFLOPS: {gflops:.2f}")
    return gflops

def compare_all(M=512, K=512, N=512, warmup=10, iterations=100):
    """对比所有版本"""
    
    print("="*80)
    print(f"Benchmarking All SGEMM Versions: C({M}x{N}) = A({M}x{K}) @ B({K}x{N})")
    print("="*80)
    print(f"Total FLOPs: {2*M*N*K:,}")
    print(f"Warmup: {warmup}, Iterations: {iterations}\n")
    
    # 准备数据
    np.random.seed(42)
    A_np = np.random.randn(M, K).astype(np.float32)
    B_np = np.random.randn(K, N).astype(np.float32)
    C_np = np.zeros((M, N), dtype=np.float32)
    
    # GPU 内存
    A_gpu = cuda.mem_alloc(A_np.nbytes)
    B_gpu = cuda.mem_alloc(B_np.nbytes)
    C_gpu = cuda.mem_alloc(C_np.nbytes)
    cuda.memcpy_htod(A_gpu, A_np)
    cuda.memcpy_htod(B_gpu, B_np)
    
    # PyTorch tensors
    A_torch = torch.from_numpy(A_np).cuda()
    B_torch = torch.from_numpy(B_np).cuda()
    
    # ========== Benchmark ==========
    print("🟢 Benchmarking Tiled SGEMM V1...")
    tiled_v1_times, C_tiled_v1 = benchmark_tiled_v1(A_gpu, B_gpu, C_gpu, M, K, N, warmup, iterations)

    print("🟢 Benchmarking Tiled SGEMM Vector Load...")
    tiled_v_vector_load_times, C_tiled_v_vector_load = benchmark_tiled_v_vector_load(A_gpu, B_gpu, C_gpu, M, K, N, warmup, iterations)


    
    print("🟡 Benchmarking PyTorch cuBLAS...")
    pytorch_times, C_pytorch = benchmark_pytorch(A_torch, B_torch, warmup, iterations)
    
    # ========== 验证正确性 ==========
    print("\n" + "="*80)
    print("CORRECTNESS VERIFICATION")
    print("="*80)
    
    verify_correctness(C_tiled_v1, C_pytorch,            "Tiled SGEMM V1")
    verify_correctness(C_tiled_v_vector_load, C_pytorch, "Tiled SGEMM V Vector Load")

    
    # ========== 性能统计 ==========
    print("\n" + "="*80)
    print("PERFORMANCE RESULTS")
    print("="*80)
    
    results = {
        "Tiled SGEMM V1": tiled_v1_times,
        "Tiled SGEMM V Vector Load": tiled_v_vector_load_times,
        "PyTorch cuBLAS": pytorch_times
    }
    
    gflops_dict = {}
    for name, times in results.items():
        gflops_dict[name] = print_performance_stats(name, times, M, N, K)
    
    # ========== 对比分析 ==========
    print("\n" + "="*80)
    print("SPEEDUP COMPARISON (relative to PyTorch)")
    print("="*80)
    
    pytorch_mean = pytorch_times.mean()
    pytorch_gflops = gflops_dict["PyTorch cuBLAS"]
    
    for name in ["Tiled SGEMM V1", "Tiled SGEMM V Vector Load"]:
        kernel_mean = results[name].mean()
        kernel_gflops = gflops_dict[name]
        
        print(f"\n🟢 {name}:")
        print(f"  Speedup: {pytorch_mean/kernel_mean:.2f}x")
        print(f"  Efficiency: {kernel_gflops/pytorch_gflops*100:.1f}% of PyTorch")
        if kernel_mean > pytorch_mean:
            print(f"  Slowdown: {kernel_mean/pytorch_mean:.2f}x slower")
    
    print("\n" + "="*80)

if __name__ == "__main__":
    test_sizes = [
        (512, 512, 512),
        (1024, 1024, 1024),
        (2048, 2048, 2048),
    ]
    
    for M, K, N in test_sizes:
        compare_all(M=M, K=K, N=N, warmup=10, iterations=100)
        print("\n\n")