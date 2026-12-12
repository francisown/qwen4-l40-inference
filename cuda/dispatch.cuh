// Experimental opt-in for one immutable GSQ-RCO model in one llama-server process.
// Keep the original model layout for MMVQ and all non-targets. On a cache miss,
// only prepare a new copy outside graph capture. Never recycle a cached device
// address inside this process (captured graphs may still reference it).
#include <mutex>
#include <unordered_map>

struct l40_copy {
    l40_tile *ptr;
    int stride;
    unsigned long long allocation_id;
};
static bool l40_try_moe(ggml_backend_cuda_context &ctx,const mmq_args &a,
                        cudaStream_t stream,const ggml_tensor *w,ggml_prec prec) {
    if (a.type_x!=GGML_TYPE_IQ3_S || !a.ids_dst || a.fusion.gate || prec!=GGML_PREC_Q8) return false;
    static const bool enabled=[](){ const char *s=getenv("L40_PAIR_GSQ"); return s && strcmp(s,"1")==0; }();
    if (!enabled || ggml_cuda_info().devices[ggml_cuda_get_device()].cc!=890 ||
        a.nchannels_x!=256 || a.nsamples_x!=1 || a.nsamples_y!=1 || a.nchannels_y!=1 ||
        a.stride_row_x!=a.ncols_x/256 || a.stride_channel_x!=a.nrows_x*a.stride_row_x ||
        !((a.nrows_x==2048 && a.ncols_x==512) || (a.nrows_x==512 && a.ncols_x==2048)) ||
        !strstr(w->name,"_exps.weight") || !ggml_is_contiguous(w)) return false;
    switch(a.J_best) {case 8: case 16: case 24: case 32: case 48: case 64: break; default:return false;}
    static std::unordered_map<const char*,l40_copy> bank;
    static std::mutex lock;
    const int stride=(int)a.stride_row_x;
    l40_tile *packed=nullptr;
    {
        std::lock_guard<std::mutex> guard(lock);
        unsigned long long allocation_id=0;
        if (cuPointerGetAttribute(&allocation_id,CU_POINTER_ATTRIBUTE_BUFFER_ID,
                                  reinterpret_cast<CUdeviceptr>(a.x))!=CUDA_SUCCESS) return false;
        auto it=bank.find(a.x);
        if(it!=bank.end()){
            if (it->second.stride!=stride || it->second.allocation_id!=allocation_id) return false;
            packed=it->second.ptr;
        } else {
            cudaStreamCaptureStatus status;
            CUDA_CHECK(cudaStreamIsCapturing(stream,&status));
            if(status!=cudaStreamCaptureStatusNone || bank.size()>=66) return false;
            const size_t size=8192*sizeof(l40_tile);
            size_t free_bytes=0,total=0;
            CUDA_CHECK(cudaMemGetInfo(&free_bytes,&total));
            if(free_bytes<size+(size_t(3)<<30)) return false;
            const auto rc=cudaMalloc(&packed,size);
            if (rc==cudaErrorMemoryAllocation) {cudaGetLastError(); return false;}
            CUDA_CHECK(rc);
            l40_pack_experts<<<4096,256,0,stream>>>(reinterpret_cast<const block_iq3_s*>(a.x),packed,stride);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaStreamSynchronize(stream));
            bank.emplace(a.x,l40_copy{packed,stride,allocation_id});
            fprintf(stderr,"L40_PAIR pack %s K=%d M=%d bytes=%zu tensors=%zu\n",w->name,(int)a.ncols_x,(int)a.nrows_x,size,bank.size());
        }
    }
    mmq_args p=a;
    p.x=reinterpret_cast<const char*>(packed);
#define RUN_L40(J) case J: { static const bool logged=[](){fprintf(stderr,"L40_PAIR launch J=%d\n",J);return true;}(); (void)logged; \
    launch_mul_mat_q<GGML_TYPE_IQ3_S,J,false,GGML_PREC_Q8,false>(ctx,p,stream);return true; }
    switch(a.J_best) {RUN_L40(8) RUN_L40(16) RUN_L40(24) RUN_L40(32) RUN_L40(48) RUN_L40(64)}
#undef RUN_L40
    return false;
}
