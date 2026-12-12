// Lossless, tiled execution layout for IQ3_S expert matrices on SM89.
// Each odd signed value v in [-15,15] is represented by (v+15)/2.
// Original FP16 global scale and eight 4-bit subscales remain unmodified.
struct alignas(16) l40_tile {
    uint4 codes[128*8];
    uint2 meta[128];
};
static_assert(sizeof(l40_tile)==128*136, "unexpected padding");

static __global__ void l40_pack_experts(const block_iq3_s *src, l40_tile *dst, int stride) {
    int b = blockIdx.x*blockDim.x + threadIdx.x;
    int row = b/stride;
    int k = b%stride;
    const block_iq3_s &q = src[b];
    auto &tile = dst[(row>>7)*stride+k];
    int i=row&127;
    unsigned scales=get_int_b2(q.scales,0);
    tile.meta[i]=make_uint2(scales,__float_as_uint(__half2float(q.d)));
#pragma unroll 1
    for(int g=0;g<8;++g){
        unsigned masks=get_int_b2(q.signs,g);
        unsigned u[8];
#pragma unroll
        for(int j=0;j<8;++j){
            unsigned mag=iq3s_grid[q.qs[8*g+j] | (((q.qh[g]>>j)&1)<<8)];
            unsigned word=0;
#pragma unroll
            for(int b0=0;b0<4;++b0){
                int v=(mag>>(8*b0))&255;
                if((masks>>(4*j+b0))&1)v=-v;
                word |= unsigned((v+15)/2)<<(8*b0);
            }
            u[j]=word;
        }
        tile.codes[8*i+g]=make_uint4(u[0]|u[4]<<4,u[1]|u[5]<<4,u[2]|u[6]<<4,u[3]|u[7]<<4);
    }
}

__device__ __forceinline__ unsigned l40_expand4(unsigned v){
    return (2u*(v&0x0f0f0f0fu)+0x71717171u)^0x80808080u;
}
__device__ __forceinline__ void l40_load_group(const char *x, int kbx0, int stride, int row, int g, int *dst, float *scale) {
    // kbx0 contains an aligned 128-row tile origin plus a K-block offset.
    const auto &tile = reinterpret_cast<const l40_tile*>(x)[(kbx0>>7)+(kbx0&(stride-1))];
    uint4 v=tile.codes[row*8+g];
    uint2 md=tile.meta[row];
    auto *words=reinterpret_cast<uint4*>(dst);
    words[0]=make_uint4(l40_expand4(v.x),l40_expand4(v.y),l40_expand4(v.z),l40_expand4(v.w));
    words[1]=make_uint4(l40_expand4(v.x>>4),l40_expand4(v.y>>4),l40_expand4(v.z>>4),l40_expand4(v.w>>4));
    *scale=__uint_as_float(md.y)*float(1+2*((md.x>>(4*g))&15));
}
