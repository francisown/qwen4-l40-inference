// Build against the actual llama.cpp MMQ template. One block per tile, no split K.
#include "mmq.cuh"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <random>
#include <string>
#include <numeric>
#include <cmath>

#define CHECK(call) do {cudaError_t err = (call); if(err!=cudaSuccess) {fprintf(stderr,"line %d: %s\n",__LINE__,cudaGetErrorString(err));exit(1);} } while(0)
template<class T> T * copy_to_gpu(std::vector<T> &v) {
    T *p=nullptr;
    CHECK(cudaMalloc(&p,v.size()*sizeof(T)));
    CHECK(cudaMemcpy(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));
    return p;
}
struct Problem {
    int k,m,n,seed;
    const char *x;
    const int *y;
    const int *ids;
    float *dst;
    std::vector<int> loads;
    std::string path;
};
template<int J> void measure(Problem &p) {
    constexpr auto type = GGML_TYPE_IQ3_S;
    const auto cfg = ggml_cuda_mmq_get_config(type,J,false,890,GGML_PREC_Q8);
    const int bytes=mmq_get_nbytes_shared(cfg,890);
    const int tile_rows=cfg.I;
    if (cfg.type!=type || p.m%tile_rows || cfg.J!=J || cfg.nthreads!=256) exit(3);
    const int ntj=(p.n+J-1)/J+256;
    std::vector<ggml_cuda_mm_id_tile_spec> tiles(ntj);
    int base=0,used=0;
    for (int e=0;e<256;e++) {
        for (int i=0;i<p.loads[e];i+=J) tiles[used++]={e,base+i,base+std::min(i+J,p.loads[e]),0};
        base+=p.loads[e];
    }
    if(base!=p.n || used>ntj) exit(4);
    auto *map=copy_to_gpu(tiles);
    const uint3 one=init_fastdiv_values(1), kb=init_fastdiv_values(p.k/256), nt=init_fastdiv_values(ntj);
    auto kernel=mul_mat_q<type,J,false,GGML_PREC_Q8,false>;
    CHECK(cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes));
    const int nti=p.m/tile_rows, blocks=nti*ntj;
    const dim3 grid=cfg.stream_k ? dim3(blocks,1,1) : dim3(ntj,nti,1);
    const dim3 block(32,8,1);
    auto launch=[&]() {
        mul_mat_q<type,J,false,GGML_PREC_Q8,false><<<grid,block,bytes>>>(
            p.x,nullptr,p.y,p.ids,map,p.dst,nullptr,nullptr,(ggml_glu_op)0,0.0f,nullptr,nullptr,
            kb,p.m,p.n,p.k/256,p.n,p.m,
            one,one,p.m*(p.k/256),0,0,one,one,0,0,0,nt);
    };
    CHECK(cudaMemset(p.dst,0xff,(size_t)p.m*p.n*sizeof(float)));
    for (int i=0;i<8;i++) launch();
    CHECK(cudaDeviceSynchronize());
    cudaEvent_t a,b;
    CHECK(cudaEventCreate(&a));CHECK(cudaEventCreate(&b));
    std::vector<float> timings;
    for (int t=0;t<11;t++) {
        CHECK(cudaEventRecord(a));
        for(int i=0;i<18;i++) launch();
        CHECK(cudaEventRecord(b));CHECK(cudaEventSynchronize(b));
        float ms;
        CHECK(cudaEventElapsedTime(&ms,a,b));
        timings.push_back(ms*1000/18);
    }
    std::sort(timings.begin(),timings.end());
    cudaFuncAttributes attr;
    CHECK(cudaFuncGetAttributes(&attr,kernel));
    std::vector<float> result((size_t)p.m*p.n);
    CHECK(cudaMemcpy(result.data(),p.dst,result.size()*4,cudaMemcpyDeviceToHost));
    for(float f:result) if (!std::isfinite(f)) {fprintf(stderr,"non-finite output\n"); exit(5);}
    std::string file=p.path+std::to_string(J)+".bin";
    FILE *o=fopen(file.c_str(),"wb");if(!o || fwrite(result.data(),4,result.size(),o)!=result.size())exit(6);
    fclose(o);
    printf("%d %d %d %d %d %zu %.4f %.4f %.4f\n",p.k,p.n,J,used,attr.numRegs,attr.localSizeBytes,timings[5],timings.front(),timings.back());
    fflush(stdout);
    CHECK(cudaFree(map));CHECK(cudaEventDestroy(a));CHECK(cudaEventDestroy(b));
}
int main(int argc,char **argv){
    if (argc!=8)return 2;
    int k=atoi(argv[3]),m=1048576/k,n=atoi(argv[4])*8,seed=atoi(argv[5]);
    std::mt19937 rng(seed);
    std::vector<char> x((size_t)256*m*k/256*sizeof(block_iq3_s));
    FILE *f=fopen(argv[1],"rb");
    if(!f || fseeko(f,atoll(argv[2]),SEEK_SET) || fread(x.data(),1,x.size(),f)!=x.size())return 7;
    fclose(f);
    std::vector<block_q8_1_mmq> y((size_t)k/128*n+128);
    for(auto &v:y){
        for(float &d:v.d4)d=(1+(rng()%2048))*0.000013f;
        for(auto &q:v.qs)q=int(rng()%255)-127;
    }
    std::vector<int> ids(n+128),counts(256,0);
    std::iota(ids.begin(),ids.begin()+n,0);
    std::shuffle(ids.begin(),ids.begin()+n,rng);
    for(int i=0;i<n/8;i++){
        bool picked[256]={};
        for(int u=0;u<8;u++) {
            int e;
            do {e = rng()%256; if(atoi(argv[6]) && rng()%4==0)e=e%32;} while(picked[e]);
            picked[e]=true;counts[e]++;
        }
    }
    float *dst;CHECK(cudaMalloc(&dst,(size_t)m*n*sizeof(float)));
    Problem p{k,m,n,seed,copy_to_gpu(x),reinterpret_cast<const int*>(copy_to_gpu(y)),copy_to_gpu(ids),dst,counts,argv[7]};
#if L40_PAIR
    l40_tile *extra;
    CHECK(cudaMalloc(&extra,8192*sizeof(l40_tile)));
    l40_pack_experts<<<4096,256>>>(reinterpret_cast<const block_iq3_s*>(p.x),extra,k/256);
    CHECK(cudaDeviceSynchronize());
    p.x=reinterpret_cast<const char*>(extra);
#endif
    measure<8>(p);measure<16>(p);measure<24>(p);measure<32>(p);measure<48>(p);measure<64>(p);
    return 0;
}
