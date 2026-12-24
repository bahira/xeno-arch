/* xeno_v3_bench.cu — standalone CUDA bench for .xeno v3 (LFM2-350M) on GB10 sm_121 */
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define CUDA_CHECK(call) do { cudaError_t _e=(call); if(_e!=cudaSuccess){ \
    fprintf(stderr,"CUDA error %s:%d: %s\n",__FILE__,__LINE__,cudaGetErrorString(_e)); exit(1);} } while(0)

#define F_UNTIED_LM_HEAD 1u
#define F_HAS_QKV_BIAS   2u
#define F_HAS_QLN        4u
#define F_HAS_EMB_NORM   8u
#define F_HAS_CONV       16u

struct XenoHeaderV3 {
    char magic[8];
    uint32_t vocab, d_model, n_layers, n_heads, n_kv, d_ff, max_seq, profile, flags, crc;
    float eps, theta;
    uint64_t f61, payload_bytes;
    uint32_t n_attn, n_conv, conv_kernel, hd, loop_start, loop_end, n_loop_iters, reserved;
    uint32_t ltypes_off, r0, r1, r2, r3, r4;
};
static_assert(sizeof(XenoHeaderV3) == 128, "hdrv3");

__constant__ int8_t d_lut[5][256];
static int8_t h_lut[5][256];
__host__ __device__ static inline float bf2f(uint16_t b){ uint32_t u=((uint32_t)b)<<16; float f; memcpy(&f,&u,4); return f; }
static void init_lut(void){
    for(int b=0;b<256;++b){ uint32_t q=(uint32_t)b; for(int nd=0;nd<5;++nd){ uint32_t d=(q*3u)>>8; q=(q*3u)&255u; h_lut[nd][b]=(int8_t)((int)d-1); } }
    CUDA_CHECK(cudaMemcpyToSymbol(d_lut, h_lut, sizeof(h_lut)));
}
__host__ __device__ static inline size_t bpr_v2(size_t cols){ return (cols+4u)/5u; }

__global__ void k_embed(float *x, const uint16_t *emb, int tok, int D){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<D) x[i]=bf2f(__ldg(&emb[(size_t)tok*(size_t)D+(size_t)i]));
}
__global__ void k_rmsnorm(float *out, const float *x, const float *g, int n, float eps){
    __shared__ float sw[8]; int tid=threadIdx.x, lane=tid&31, warp=tid>>5;
    float ss=0; for(int i=tid;i<n;i+=256){ float v=__ldg(&x[i]); ss+=v*v; }
    for(int o=16;o>0;o>>=1) ss+=__shfl_down_sync(0xFFFFFFFFu,ss,o);
    if(lane==0) sw[warp]=ss; __syncthreads();
    float tot=sw[0]+sw[1]+sw[2]+sw[3]+sw[4]+sw[5]+sw[6]+sw[7];
    float inv=rsqrtf(tot/(float)n+eps);
    for(int i=tid;i<n;i+=256) out[i]=__ldg(&x[i])*inv*__ldg(&g[i]);
}
__global__ void k_rmsnorm_quant(float *tmp, int *xq, float *scout, const float *x, const float *g, int n, float eps){
    __shared__ float sw[8]; int tid=threadIdx.x, lane=tid&31, warp=tid>>5;
    float ss=0; for(int i=tid;i<n;i+=256){ float v=__ldg(&x[i]); ss+=v*v; }
    for(int o=16;o>0;o>>=1) ss+=__shfl_down_sync(0xFFFFFFFFu,ss,o);
    if(lane==0) sw[warp]=ss; __syncthreads();
    float tot=sw[0]+sw[1]+sw[2]+sw[3]+sw[4]+sw[5]+sw[6]+sw[7];
    float inv=rsqrtf(tot/(float)n+eps), amax=0;
    for(int i=tid;i<n;i+=256){ float v=__ldg(&x[i])*inv*__ldg(&g[i]); tmp[i]=v; float a=fabsf(v); if(a>amax) amax=a; }
    for(int o=16;o>0;o>>=1){ float oo=__shfl_down_sync(0xFFFFFFFFu,amax,o); if(oo>amax) amax=oo; }
    if(lane==0) sw[warp]=amax; __syncthreads();
    float m=fmaxf(fmaxf(fmaxf(sw[0],sw[1]),fmaxf(sw[2],sw[3])),fmaxf(fmaxf(sw[4],sw[5]),fmaxf(sw[6],sw[7])));
    float sc=m/127.0f, isc=(sc>1e-12f)?(1.0f/sc):0.0f; if(tid==0) *scout=sc;
    int n4=n>>2; for(int c4=tid;c4<n4;c4+=256){ uint32_t pk=0; for(int k=0;k<4;++k){ int q=__float2int_rn(tmp[c4*4+k]*isc); if(q>127)q=127; if(q<-127)q=-127; pk|=((uint32_t)(uint8_t)(int8_t)q)<<(8*k);} xq[c4]=(int)pk; }
}
__global__ void k_b243_gemv(float *out, const uint8_t *pk, const float *sc, const int *xq, const float *xsc, int rows, int cols){
    __shared__ int8_t sl[5][256];
    for(int i=threadIdx.x;i<5*256;i+=blockDim.x) sl[i>>8][i&255]=d_lut[i>>8][i&255];
    __syncthreads();
    int row=(blockIdx.x*blockDim.x+threadIdx.x)>>5, lane=threadIdx.x&31; if(row>=rows) return;
    size_t bpr=bpr_v2((size_t)cols); const uint8_t *rp=pk+(size_t)row*bpr;
    int full=cols/5, rem=cols-full*5, acc=0; const int8_t *xb=(const int8_t*)xq;
    for(int bi=lane;bi<full;bi+=32){ uint8_t b=__ldg(&rp[bi]); int c0=bi*5;
        acc+=(int32_t)sl[0][b]*xb[c0]+(int32_t)sl[1][b]*xb[c0+1]+(int32_t)sl[2][b]*xb[c0+2]+(int32_t)sl[3][b]*xb[c0+3]+(int32_t)sl[4][b]*xb[c0+4]; }
    if(rem>0 && lane<rem){ uint8_t b=__ldg(&rp[full]); acc+=(int32_t)sl[lane][b]*xb[full*5+lane]; }
    for(int o=16;o>0;o>>=1) acc+=__shfl_down_sync(0xFFFFFFFFu,acc,o);
    if(lane==0) out[row]=(float)acc*__ldg(&sc[row])*(*xsc);
}
__global__ void k_quant_i8(int *xq, float *scout, const float *x, int n){
    __shared__ float sw[8]; int tid=threadIdx.x, lane=tid&31, warp=tid>>5;
    float amax=0; for(int i=tid;i<n;i+=256){ float a=fabsf(__ldg(&x[i])); if(a>amax) amax=a; }
    for(int o=16;o>0;o>>=1){ float oo=__shfl_down_sync(0xFFFFFFFFu,amax,o); if(oo>amax) amax=oo; }
    if(lane==0) sw[warp]=amax; __syncthreads();
    float m=fmaxf(fmaxf(fmaxf(sw[0],sw[1]),fmaxf(sw[2],sw[3])),fmaxf(fmaxf(sw[4],sw[5]),fmaxf(sw[6],sw[7])));
    float sc=m/127.0f, isc=(sc>1e-12f)?(1.0f/sc):0.0f; if(tid==0) *scout=sc;
    int n4=n>>2; for(int c4=tid;c4<n4;c4+=256){ uint32_t pk=0; for(int k=0;k<4;++k){ int q=__float2int_rn(x[c4*4+k]*isc); if(q>127)q=127; if(q<-127)q=-127; pk|=((uint32_t)(uint8_t)(int8_t)q)<<(8*k);} xq[c4]=(int)pk; }
}
__global__ void k_res_rms_quant(float *tmp, int *xq, float *scout, float *x, const float *yr, const float *g, int n, float eps){
    __shared__ float sw[8]; int tid=threadIdx.x, lane=tid&31, warp=tid>>5;
    float ss=0; for(int i=tid;i<n;i+=256){ float v=x[i]+__ldg(&yr[i]); x[i]=v; ss+=v*v; }
    for(int o=16;o>0;o>>=1) ss+=__shfl_down_sync(0xFFFFFFFFu,ss,o);
    if(lane==0) sw[warp]=ss; __syncthreads();
    float tot=sw[0]+sw[1]+sw[2]+sw[3]+sw[4]+sw[5]+sw[6]+sw[7];
    float inv=rsqrtf(tot/(float)n+eps), amax=0;
    for(int i=tid;i<n;i+=256){ float v=x[i]*inv*__ldg(&g[i]); tmp[i]=v; float a=fabsf(v); if(a>amax) amax=a; }
    for(int o=16;o>0;o>>=1){ float oo=__shfl_down_sync(0xFFFFFFFFu,amax,o); if(oo>amax) amax=oo; }
    if(lane==0) sw[warp]=amax; __syncthreads();
    float m=fmaxf(fmaxf(fmaxf(sw[0],sw[1]),fmaxf(sw[2],sw[3])),fmaxf(fmaxf(sw[4],sw[5]),fmaxf(sw[6],sw[7])));
    float sc=m/127.0f, isc=(sc>1e-12f)?(1.0f/sc):0.0f; if(tid==0) *scout=sc;
    int n4=n>>2; for(int c4=tid;c4<n4;c4+=256){ uint32_t pk=0; for(int k=0;k<4;++k){ int q=__float2int_rn(tmp[c4*4+k]*isc); if(q>127)q=127; if(q<-127)q=-127; pk|=((uint32_t)(uint8_t)(int8_t)q)<<(8*k);} xq[c4]=(int)pk; }
}
__global__ void k_add(float *x, const float *y, int n){ int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) x[i]+=__ldg(&y[i]); }
__global__ void k_swiglu(float *out, const float *g, const float *u, int n){ int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n){ float gv=__ldg(&g[i]); out[i]=(gv/(1.0f+expf(-gv)))*__ldg(&u[i]); } }
__global__ void k_per_head_ln(float *q, const float *wln, int nh, int hd, float eps){
    int h=blockIdx.x; int tid=threadIdx.x; if(h>=nh) return; float *v=q+(size_t)h*hd;
    float ss=v[tid]*v[tid];
    for(int o=16;o>0;o>>=1) ss+=__shfl_xor_sync(0xFFFFFFFFu,ss,o);
    __shared__ float sw[8]; int lane=tid&31, warp=tid>>5, nw=blockDim.x>>5;
    if(lane==0) sw[warp]=ss; __syncthreads();
    float tot=0; for(int w=0;w<nw;++w) tot+=sw[w];
    float inv=rsqrtf(tot/(float)hd+eps);
    v[tid]=v[tid]*inv*wln[tid];
}
__global__ void k_rope(float *v, int nh, int hd, int pos, float theta){
    int h=blockIdx.x, i=threadIdx.x, half=hd/2; if(h>=nh || i>=half) return;
    float *vh=v+(size_t)h*hd;
    float freq=1.0f/powf(theta,(float)(2*i)/(float)hd);
    float ang=(float)pos*freq, cs=cosf(ang), sn=sinf(ang);
    float x0=vh[i], x1=vh[i+half]; vh[i]=x0*cs-x1*sn; vh[i+half]=x1*cs+x0*sn;
}
__global__ void k_gqa_attn(float *out, const float *q, float *kc, float *vc, float *scores, const float *kn, const float *vn, int pos, int H, int KVH, int hd, int max_seq){
    int h=blockIdx.x; if(h>=H) return; int rep=H/KVH, kvh=h/rep; int tid=threadIdx.x, lane=tid&31, warp=tid>>5, nw=blockDim.x>>5;
    float *k=kc+(size_t)kvh*max_seq*hd, *v=vc+(size_t)kvh*max_seq*hd;
    if(tid<hd){ k[(size_t)pos*hd+tid]=kn[(size_t)kvh*hd+tid]; v[(size_t)pos*hd+tid]=vn[(size_t)kvh*hd+tid]; }
    __syncthreads();
    float *sc=scores+(size_t)h*max_seq; float invd=rsqrtf((float)hd);
    float qd=(tid<hd)?q[(size_t)h*hd+tid]:0.0f; __shared__ float sw[8];
    float mx=-3.4e38f;
    for(int t=0;t<=pos;++t){ float pr=(tid<hd)?qd*k[(size_t)t*hd+tid]:0.0f;
        for(int o=16;o>0;o>>=1) pr+=__shfl_down_sync(0xFFFFFFFFu,pr,o);
        if(lane==0) sw[warp]=pr; __syncthreads(); float dot=0; for(int w=0;w<nw;++w) dot+=sw[w];
        float val=dot*invd; if(tid==0) sc[t]=val; if(val>mx) mx=val; __syncthreads(); }
    float den=0; for(int t=tid;t<=pos;t+=blockDim.x){ float e=expf(sc[t]-mx); sc[t]=e; den+=e; }
    for(int o=16;o>0;o>>=1) den+=__shfl_down_sync(0xFFFFFFFFu,den,o);
    if(lane==0) sw[warp]=den; __syncthreads(); float ds=0; for(int w=0;w<nw;++w) ds+=sw[w];
    float idd=1.0f/ds;
    if(tid<hd){ float acc=0; for(int t=0;t<=pos;++t) acc=fmaf(sc[t]*idd, v[(size_t)t*hd+tid], acc); out[(size_t)h*hd+tid]=acc; }
}
__global__ void k_conv(const float *bcx, const float *cw, float *out, float *st, int D, int ck){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=D) return;
    float Bv=bcx[i], Cv=bcx[D+i], xv=bcx[2*D+i];
    float hx=Bv*xv;
    float *s=st+(size_t)i*ck;
    for(int t=0;t<ck-1;++t) s[t]=s[t+1];
    s[ck-1]=hx;
    float co=0; for(int k=0;k<ck;++k) co+=cw[(size_t)i*ck+k]*s[k];
    out[i]=Cv*co;
}
__global__ void k_lm_head(float *logits, const uint16_t *emb, const float *x, int V, int D){
    int row=(blockIdx.x*blockDim.x+threadIdx.x)>>4, lane=threadIdx.x&15; if(row>=V) return;
    const uint16_t *wr=emb+(size_t)row*D; float acc=0;
    for(int c=lane;c<D;c+=16) acc=fmaf(bf2f(__ldg(&wr[c])), __ldg(&x[c]), acc);
    acc+=__shfl_down_sync(0xFFFFFFFFu,acc,8,16); acc+=__shfl_down_sync(0xFFFFFFFFu,acc,4,16);
    acc+=__shfl_down_sync(0xFFFFFFFFu,acc,2,16); acc+=__shfl_down_sync(0xFFFFFFFFu,acc,1,16);
    if(lane==0) logits[row]=acc;
}
static int argmax_cpu(const float *v, int n){ int bi=0; float bv=v[0]; for(int i=1;i<n;++i) if(v[i]>bv){bv=v[i];bi=i;} return bi; }

int main(int argc, char **argv){
    if(argc<2){ fprintf(stderr,"usage: %s model.xeno tokens_csv steps\n",argv[0]); return 1; }
    const char *path=argv[1]; std::vector<int> prompt; std::string csv=argc>2?argv[2]:"1"; int steps=argc>3?atoi(argv[3]):8;
    size_t s0=0; while(s0<csv.size()){ size_t c=csv.find(',',s0); prompt.push_back(atoi(csv.substr(s0,c==std::string::npos?std::string::npos:c-s0).c_str())); if(c==std::string::npos) break; s0=c+1; }
    init_lut();
    int fd=open(path,O_RDONLY); if(fd<0){perror("open");return 1;} struct stat st; fstat(fd,&st); size_t fsz=st.st_size;
    uint8_t *map=(uint8_t*)mmap(nullptr,fsz,PROT_READ,MAP_PRIVATE,fd,0);
    XenoHeaderV3 h; memcpy(&h,map,sizeof(h));
    if(memcmp(h.magic,"XENOV3\0\0",8)){ fprintf(stderr,"bad magic\n"); return 1; }
    int V=h.vocab,D=h.d_model,L=h.n_layers,H=h.n_heads,KVH=h.n_kv,F=h.d_ff,hd=h.hd,ck=h.conv_kernel,kvD=KVH*hd;
    size_t bprD=bpr_v2(D),bprF=bpr_v2(F);
    const uint8_t *base=map+128; const uint16_t *tok_emb=(const uint16_t*)base;
    const uint8_t *p=base+(size_t)V*D*2;
    const float *emb_norm_h=NULL; if(h.flags&F_HAS_EMB_NORM){ emb_norm_h=(const float*)p; p+=D*4; }
    const uint32_t *lt=(const uint32_t*)(base+h.ltypes_off);
    struct LV{ int lt; const float *op,*qsc,*ksc,*vsc,*qln,*kln,*in_sc,*out_sc,*cw,*ffn,*gsc,*usc,*dsc; const uint8_t *qpk,*kpk,*vpk,*in_pk,*out_pk,*gpk,*upk,*dpk; };
    std::vector<LV> lay(L);
    for(int l=0;l<L;++l){ LV &v=lay[l]; v.lt=(int)lt[l]; v.qln=v.kln=NULL;
        v.op=(const float*)p; p+=D*4;
        if(v.lt==1){ v.in_sc=(const float*)p; p+=(size_t)3*D*4; v.in_pk=p; p+=(size_t)(3*D)*bprD; v.cw=(const float*)p; p+=(size_t)D*ck*4; v.out_sc=(const float*)p; p+=D*4; v.out_pk=p; p+=(size_t)D*bprD; }
        else { v.qsc=(const float*)p; p+=D*4; v.qpk=p; p+=(size_t)D*bprD; v.ksc=(const float*)p; p+=kvD*4; v.kpk=p; p+=(size_t)kvD*bprD; v.vsc=(const float*)p; p+=kvD*4; v.vpk=p; p+=(size_t)kvD*bprD;
            if(h.flags&F_HAS_QLN){ v.qln=(const float*)p; p+=hd*4; v.kln=(const float*)p; p+=hd*4; }
            v.out_sc=(const float*)p; p+=D*4; v.out_pk=p; p+=(size_t)D*bprD; }
        v.ffn=(const float*)p; p+=D*4; v.gsc=(const float*)p; p+=F*4; v.gpk=p; p+=(size_t)F*bprD;
        v.usc=(const float*)p; p+=F*4; v.upk=p; p+=(size_t)F*bprD; v.dsc=(const float*)p; p+=D*4; v.dpk=p; p+=(size_t)D*bprF;
    }
    const float *fn=(const float*)p; p+=D*4;
    const uint16_t *lm_head=(h.flags&F_UNTIED_LM_HEAD)?(const uint16_t*)p:tok_emb;
    size_t payload = (size_t)(p-base);
    printf("XENOV3_OK V=%d D=%d L=%d H=%d KVH=%d F=%d hd=%d ck=%d flags=%u\n",V,D,L,H,KVH,F,hd,ck,h.flags);
    uint8_t *dp=nullptr; CUDA_CHECK(cudaMalloc(&dp,payload)); CUDA_CHECK(cudaMemcpy(dp,base,payload,cudaMemcpyHostToDevice));
    munmap(map,fsz); close(fd);
    ptrdiff_t delta=(ptrdiff_t)(dp-base);
    const uint16_t *d_emb=(const uint16_t*)((const uint8_t*)tok_emb+delta);
    std::vector<LV> dl(L);
    for(int l=0;l<L;++l){ LV &s=lay[l],&d=dl[l]; d=s;
        #define FIX(f) if(s.f) d.f=(decltype(s.f))((const uint8_t*)s.f+delta)
        FIX(op); FIX(qsc); FIX(ksc); FIX(vsc); FIX(qln); FIX(kln); FIX(in_sc); FIX(out_sc); FIX(cw); FIX(ffn); FIX(gsc); FIX(usc); FIX(dsc);
        FIX(qpk); FIX(kpk); FIX(vpk); FIX(in_pk); FIX(out_pk); FIX(gpk); FIX(upk); FIX(dpk);
        #undef FIX
    }
    const float *d_fn=(const float*)((const uint8_t*)fn+delta);
    const float *d_embn=(h.flags&F_HAS_EMB_NORM)?(const float*)((const uint8_t*)emb_norm_h+delta):NULL;
    const uint16_t *d_lm=(const uint16_t*)((const uint8_t*)lm_head+delta);
    int kv_seq=h.max_seq; if(kv_seq>512) kv_seq=512;
    int plen=(int)prompt.size();
    int max_steps=steps; if(plen+max_steps-1>kv_seq) max_steps=kv_seq-plen+1;
    float *dx,*tmp,*gate,*up,*sw,*q,*k,*v,*att,*proj,*bcx,*cst,*logits,*scores,*xsc;
    int *xq; float *kc,*vc,*cstate;
    CUDA_CHECK(cudaMalloc(&dx,D*4)); CUDA_CHECK(cudaMalloc(&tmp,D*4)); CUDA_CHECK(cudaMalloc(&gate,F*4)); CUDA_CHECK(cudaMalloc(&up,F*4)); CUDA_CHECK(cudaMalloc(&sw,F*4));
    CUDA_CHECK(cudaMalloc(&q,D*4)); CUDA_CHECK(cudaMalloc(&k,kvD*4)); CUDA_CHECK(cudaMalloc(&v,kvD*4)); CUDA_CHECK(cudaMalloc(&att,D*4)); CUDA_CHECK(cudaMalloc(&proj,D*4));
    CUDA_CHECK(cudaMalloc(&bcx,3*D*4)); CUDA_CHECK(cudaMalloc(&cst,D*4)); CUDA_CHECK(cudaMalloc(&logits,V*4)); CUDA_CHECK(cudaMalloc(&scores,H*kv_seq*4)); CUDA_CHECK(cudaMalloc(&xsc,4));
    CUDA_CHECK(cudaMalloc(&xq,((F>D?F:D)/4+1)*4));
    size_t kvf=(size_t)L*KVH*kv_seq*hd; CUDA_CHECK(cudaMalloc(&kc,kvf*4)); CUDA_CHECK(cudaMalloc(&vc,kvf*4));
    CUDA_CHECK(cudaMalloc(&cstate,(size_t)L*D*ck*4)); CUDA_CHECK(cudaMemset(kc,0,kvf*4)); CUDA_CHECK(cudaMemset(vc,0,kvf*4)); CUDA_CHECK(cudaMemset(cstate,0,(size_t)L*D*ck*4));
    std::vector<float> hl(V);
    auto step=[&](int tok,int pos)->int{
        k_embed<<<(D+255)/256,256>>>(dx,d_emb,tok,D);
        for(int l=0;l<L;++l){ LV &lv=dl[l];
            k_rmsnorm_quant<<<1,256>>>(tmp,xq,xsc,dx,lv.op,D,h.eps);
            if(lv.lt==1){
                k_b243_gemv<<<(3*D+7)/8,256>>>(bcx,lv.in_pk,lv.in_sc,xq,xsc,3*D,D);
                k_conv<<<(D+255)/256,256>>>(bcx,lv.cw,cst,cstate+(size_t)l*D*ck,D,ck);
                k_quant_i8<<<1,256>>>(xq,xsc,cst,D);
                k_b243_gemv<<<(D+7)/8,256>>>(proj,lv.out_pk,lv.out_sc,xq,xsc,D,D);
                k_add<<<(D+255)/256,256>>>(dx,proj,D);
            } else {
                k_b243_gemv<<<(D+7)/8,256>>>(q,lv.qpk,lv.qsc,xq,xsc,D,D);
                k_b243_gemv<<<(kvD+7)/8,256>>>(k,lv.kpk,lv.ksc,xq,xsc,kvD,D);
                k_b243_gemv<<<(kvD+7)/8,256>>>(v,lv.vpk,lv.vsc,xq,xsc,kvD,D);
                if(lv.qln){ k_per_head_ln<<<H,hd>>>(q,lv.qln,H,hd,h.eps); k_per_head_ln<<<KVH,hd>>>(k,lv.kln,KVH,hd,h.eps); }
                k_rope<<<H,hd/2>>>(q,H,hd,pos,h.theta); k_rope<<<KVH,hd/2>>>(k,KVH,hd,pos,h.theta);
                float *kcl=kc+(size_t)l*KVH*kv_seq*hd, *vcl=vc+(size_t)l*KVH*kv_seq*hd;
                k_gqa_attn<<<H,128>>>(att,q,kcl,vcl,scores,k,v,pos,H,KVH,hd,kv_seq);
                k_quant_i8<<<1,256>>>(xq,xsc,att,D);
                k_b243_gemv<<<(D+7)/8,256>>>(proj,lv.out_pk,lv.out_sc,xq,xsc,D,D);
                k_add<<<(D+255)/256,256>>>(dx,proj,D);
            }
            k_rmsnorm_quant<<<1,256>>>(tmp,xq,xsc,dx,lv.ffn,D,h.eps);
            k_b243_gemv<<<(F+7)/8,256>>>(gate,lv.gpk,lv.gsc,xq,xsc,F,D);
            k_b243_gemv<<<(F+7)/8,256>>>(up,lv.upk,lv.usc,xq,xsc,F,D);
            k_swiglu<<<(F+255)/256,256>>>(sw,gate,up,F);
            k_quant_i8<<<1,256>>>(xq,xsc,sw,F);
            k_b243_gemv<<<(D+7)/8,256>>>(proj,lv.dpk,lv.dsc,xq,xsc,D,F);
            k_add<<<(D+255)/256,256>>>(dx,proj,D);
        }
        if(d_embn) k_rmsnorm<<<1,256>>>(tmp,dx,d_embn,D,h.eps); else k_rmsnorm<<<1,256>>>(tmp,dx,d_fn,D,h.eps);
        k_lm_head<<<(V+15)/16,256>>>(logits,d_lm,tmp,V,D);
        CUDA_CHECK(cudaMemcpy(hl.data(),logits,(size_t)V*4,cudaMemcpyDeviceToHost));
        return argmax_cpu(hl.data(),V);
    };
    int total=plen+max_steps-1;
    int cur=prompt[0];
    printf("GENERATED:");
    int last=0;
    for(int pos=0;pos<total;++pos){
        if(pos<plen) cur=prompt[pos];
        last=step(cur,pos);
        if(pos>=plen-1){ cur=last; printf(" %d",cur); fflush(stdout); }
    }
    printf("\n");

    /* warm decode timing: reset state by rerun with fresh buffers? Simple timing on decode only from pos=plen-1 */
    /* reset caches & conv state */
    CUDA_CHECK(cudaMemset(kc,0,kvf*4)); CUDA_CHECK(cudaMemset(vc,0,kvf*4)); CUDA_CHECK(cudaMemset(cstate,0,(size_t)L*D*ck*4));
    cur=prompt[0];
    for(int pos=0;pos<plen;++pos){ cur=(pos<plen)?prompt[pos]:cur; step(cur,pos); }
    /* warm one decode */
    for(int w=0;w<2;++w){ cur=step(cur,plen+w); }
    int ntimed=max_steps-1; if(ntimed<1) ntimed=1;
    if(plen+2+ntimed>kv_seq) ntimed=kv_seq-(plen+2);
    if(ntimed<1){ printf("GPU_BENCH: too short\n"); return 0; }
    cudaEvent_t ev0,ev1; CUDA_CHECK(cudaEventCreate(&ev0)); CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0));
    for(int s=0;s<ntimed;++s){ cur=step(cur,plen+2+s); }
    CUDA_CHECK(cudaEventRecord(ev1)); CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms=0; CUDA_CHECK(cudaEventElapsedTime(&ms,ev0,ev1));
    printf("GPU_BENCH: steps=%d decode_ms=%.3f tok_s=%.2f (B=%d)\n",ntimed,ms,(double)ntimed*1000.0/ms,plen+2+ntimed);
    return 0;
}
