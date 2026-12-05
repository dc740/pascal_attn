// CUTLASS sm61 dp4a tiled-GEMM feasibility probe for prefill shapes.
// It measures the core integer GEMM only. Dynamic activation quantization,
// group-scale application, residual planes, and fp16 output conversion are
// intentionally excluded and accounted for separately in the roofline notes.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cutlass/cutlass.h>
#include <cutlass/gemm/device/gemm.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <cutlass/layout/matrix.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <vector>

#define CUDA_CHECK(expr) do { cudaError_t e=(expr); if(e!=cudaSuccess){fprintf(stderr,"CUDA %s at %d\n",cudaGetErrorString(e),__LINE__);exit(2);} } while(0)
#define CUTLASS_CHECK(expr) do { cutlass::Status s=(expr); if(s!=cutlass::Status::kSuccess){fprintf(stderr,"CUTLASS status %d at %d\n",(int)s,__LINE__);exit(2);} } while(0)
#define CUBLAS_CHECK(expr) do { cublasStatus_t s=(expr); if(s!=CUBLAS_STATUS_SUCCESS){fprintf(stderr,"CUBLAS status %d at %d\n",(int)s,__LINE__);exit(2);} } while(0)

using GemmS8 = cutlass::gemm::device::Gemm<
    int8_t, cutlass::layout::RowMajor,
    int8_t, cutlass::layout::ColumnMajor,
    int32_t, cutlass::layout::RowMajor,
    int32_t,
    cutlass::arch::OpClassSimt,
    cutlass::arch::Sm61,
    cutlass::gemm::GemmShape<128,256,32>,
    cutlass::gemm::GemmShape<64,64,32>,
    cutlass::gemm::GemmShape<1,1,4>,
    cutlass::epilogue::thread::LinearCombination<int32_t,1,int32_t,float>,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
    2>;

template<typename T>
struct DevBuf {
    T* p=nullptr; size_t n=0;
    explicit DevBuf(size_t n_):n(n_){CUDA_CHECK(cudaMalloc(&p,n*sizeof(T)));}
    ~DevBuf(){if(p)cudaFree(p);}
    void copy_in(const std::vector<T>& v){CUDA_CHECK(cudaMemcpy(p,v.data(),n*sizeof(T),cudaMemcpyHostToDevice));}
    void copy_out(std::vector<T>& v)const{v.resize(n);CUDA_CHECK(cudaMemcpy(v.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost));}
};

struct CutlassRunner {
    GemmS8 gemm;
    GemmS8::Arguments args;
    void* workspace=nullptr;
    size_t workspace_size=0;
    CutlassRunner(const int8_t* A,const int8_t* B,int32_t* C,int M,int N,int K) {
        args = GemmS8::Arguments(
            {M,N,K},
            {A, cutlass::layout::RowMajor(K)},
            {B, cutlass::layout::ColumnMajor(K)},
            {C, cutlass::layout::RowMajor(N)},
            {C, cutlass::layout::RowMajor(N)},
            {1.0f,0.0f},
            1);
        CUTLASS_CHECK(gemm.can_implement(args));
        workspace_size = GemmS8::get_workspace_size(args);
        if (workspace_size) CUDA_CHECK(cudaMalloc(&workspace,workspace_size));
        CUTLASS_CHECK(gemm.initialize(args,workspace));
    }
    ~CutlassRunner(){if(workspace)cudaFree(workspace);}
    void operator()(){CUTLASS_CHECK(gemm());}
};

static void cublas_fp16_rowmajor(cublasHandle_t handle,const __half* W,const __half* X,__half* Y,int N,int K,int M){
    const float alpha=1.0f,beta=0.0f;
    CUBLAS_CHECK(cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,N,M,K,&alpha,W,CUDA_R_16F,K,X,CUDA_R_16F,K,&beta,Y,CUDA_R_16F,N,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
}

static float time_kernel_ms(const std::function<void()>& fn,int warmup,int iters){
    for(int i=0;i<warmup;++i)fn();
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t s,t; CUDA_CHECK(cudaEventCreate(&s)); CUDA_CHECK(cudaEventCreate(&t));
    CUDA_CHECK(cudaEventRecord(s));
    for(int i=0;i<iters;++i)fn();
    CUDA_CHECK(cudaEventRecord(t)); CUDA_CHECK(cudaEventSynchronize(t));
    float ms; CUDA_CHECK(cudaEventElapsedTime(&ms,s,t));
    CUDA_CHECK(cudaEventDestroy(s)); CUDA_CHECK(cudaEventDestroy(t));
    return ms/iters;
}

static bool correctness_test(){
    const int M=128,N=128,K=128;
    std::vector<int8_t>A((size_t)M*K),B((size_t)N*K);
    std::mt19937 rng(123);std::uniform_int_distribution<int>d(-20,20);
    for(auto&x:A)x=(int8_t)d(rng);for(auto&x:B)x=(int8_t)d(rng);
    DevBuf<int8_t>dA(A.size()),dB(B.size());DevBuf<int32_t>dC((size_t)M*N);
    dA.copy_in(A);dB.copy_in(B);
    CutlassRunner runner(dA.p,dB.p,dC.p,M,N,K);
    runner();CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<int32_t>got;dC.copy_out(got);
    int errors=0;
    for(int m=0;m<M;++m)for(int n=0;n<N;++n){
        int ref=0;for(int k=0;k<K;++k)ref+=(int)A[(size_t)m*K+k]*(int)B[(size_t)n*K+k];
        if(ref!=got[(size_t)m*N+n])++errors;
    }
    printf("correctness_cutlass_sm61 errors=%d %s\n",errors,errors?"FAIL":"PASS");
    return errors==0;
}

struct Shape{const char*name;int n,k;};
int main(int argc,char**argv){
    int device=0,iters=30;if(argc>1)device=atoi(argv[1]);if(argc>2)iters=atoi(argv[2]);
    CUDA_CHECK(cudaSetDevice(device));
    cudaDeviceProp prop{};CUDA_CHECK(cudaGetDeviceProperties(&prop,device));
    printf("device %d %s sm%d%d\n",device,prop.name,prop.major,prop.minor);
    if(!correctness_test())return 1;
    cublasHandle_t handle;CUBLAS_CHECK(cublasCreate(&handle));
    const Shape shapes[]={{"square4096",4096,4096},{"gdn_qkvish",8192,2560},{"gdn_outish",2560,4096},{"mlp_gate_up",18432,2560},{"mlp_down",2560,9216}};
    const int ms[]={256,1024,4096};
    std::mt19937 rng(456);std::uniform_int_distribution<int>d(-127,127);std::uniform_real_distribution<float>fd(-0.2f,0.2f);
    printf("shape,M,N,K,cutlass_ms,cutlass_tops,fp16_ms,fp16_tflops,cutlass_speedup\n");
    for(const Shape&s:shapes)for(int M:ms){
        int N=s.n,K=s.k;
        std::vector<int8_t>A((size_t)M*K),B((size_t)N*K);
        for(auto&x:A)x=(int8_t)d(rng);for(auto&x:B)x=(int8_t)d(rng);
        std::vector<__half>Ah((size_t)M*K),Bh((size_t)N*K);
        for(auto&x:Ah)x=__float2half(fd(rng));for(auto&x:Bh)x=__float2half(fd(rng));
        DevBuf<int8_t>dA(A.size()),dB(B.size());DevBuf<int32_t>dC((size_t)M*N);
        DevBuf<__half>dAh(Ah.size()),dBh(Bh.size()),dYh((size_t)M*N);
        dA.copy_in(A);dB.copy_in(B);dAh.copy_in(Ah);dBh.copy_in(Bh);
        CutlassRunner runner(dA.p,dB.p,dC.p,M,N,K);
        auto ifn=[&]{runner();};
        auto hfn=[&]{cublas_fp16_rowmajor(handle,dBh.p,dAh.p,dYh.p,N,K,M);};
        float ims=time_kernel_ms(ifn,3,iters);CUDA_CHECK(cudaGetLastError());
        float hms=time_kernel_ms(hfn,3,std::max(3,iters/2));CUDA_CHECK(cudaGetLastError());CUDA_CHECK(cudaDeviceSynchronize());
        double ops=2.0*(double)M*N*K;
        double tops=ops/(ims*1e-3)/1e12;
        double tf=ops/(hms*1e-3)/1e12;
        printf("%s,%d,%d,%d,%.4f,%.3f,%.4f,%.3f,%.3f\n",s.name,M,N,K,ims,tops,hms,tf,hms/ims);
    }
    CUBLAS_CHECK(cublasDestroy(handle));
    return 0;
}
