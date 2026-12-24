/* xeno_jeeves_bench.cu — standalone CUDA bench for Jeeves-Small-95M (looped, value residual, input injection).
 * Loads HF safetensors F32 weights directly. Arch: GQA 9/3 hd=64 D=576 F=1536 L=22 (11 early + loop + 10 late).
 * loop_block_idx=11, n_loop_iters=6, use_input_injection, use_value_residual (alpha_logit per layer).
 * Interleaved-pair RoPE (pairs (0,1),(2,3),...). fp32 weights, 459 MB, resident on GB10.
 */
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

static const int V=32000, D=576, H=9, KVH=3, HD=64, F=1536;
static const int L_EARLY=11, N_LOOP=6, L_LATE=10;
static const float EPS=1e-5f, THETA=10000.0f;
static const int MAX_SEQ=1024;

__global__ void k_embed(float *x, const float *emb, int tok){
    int i=threadIdx.x+blockIdx.x*blockDim.x; if(i<D) x[i]=emb[(size_t)tok*D+i];
}
__global__ void k_rmsnorm(float *out, const float *x, const float *g, int n, float eps){
    __shared__ float sw[8]; int tid=threadIdx.x, lane=tid&31, warp=tid>>5;
    float ss=0; for(int i=tid;i<n;i+=256){ float v=x[i]; ss+=v*v; }
    for(int o=16;o>0;o>>=1) ss+=__shfl_down_sync(0xFFFFFFFFu,ss,o);
    if(lane==0) sw[warp]=ss; __syncthreads();
    float tot=sw[0]+sw[1]+sw[2]+sw[3]+sw[4]+sw[5]+sw[6]+sw[7];
    float inv=rsqrtf(tot/(float)n+eps);
    for(int i=tid;i<n;i+=256) out[i]=x[i]*inv*g[i];
}
__global__ void k_gemv(float *out, const float *W, const float *x, int rows, int cols){
    int row=(blockIdx.x*blockDim.x+threadIdx.x)>>5, lane=threadIdx.x&31; if(row>=rows) return;
    const float *wr=W+(size_t)row*cols; float acc=0;
    for(int c=lane;c<cols;c+=32) acc+=wr[c]*x[c];
    for(int o=16;o>0;o>>=1) acc+=__shfl_down_sync(0xFFFFFFFFu,acc,o);
    if(lane==0) out[row]=acc;
}
__global__ void k_add(float *x, const float *y, int n){ int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) x[i]+=y[i]; }
__global__ void k_swiglu(float *out, const float *g, const float *u, int n){ int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n){ float gv=g[i]; out[i]=(gv/(1.0f+expf(-gv)))*u[i]; } }
__global__ void k_vres(float *v, const float *fv, int n, float sigma){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) v[i]=(1.0f-sigma)*v[i]+sigma*fv[i];
}
__global__ void k_interleaved_rope(float *v, int nh, int hd, int pos, float theta){
    int h=blockIdx.x, i=threadIdx.x, half=hd/2; if(h>=nh || i>=half) return;
    float *vh=v+(size_t)h*hd;
    float freq=1.0f/powf(theta,(float)(2*i)/(float)hd);
    float ang=(float)pos*freq, cs=cosf(ang), sn=sinf(ang);
    float r=vh[2*i], im=vh[2*i+1];
    vh[2*i]=r*cs-im*sn; vh[2*i+1]=r*sn+im*cs;
}
__global__ void k_gqa_attn(float *out, const float *q, float *kc, float *vc, float *scores, const float *kn, const float *vn, int pos, int H_, int KVH_, int hd, int max_seq){
    int h=blockIdx.x; if(h>=H_) return; int rep=H_/KVH_, kvh=h/rep; int tid=threadIdx.x, lane=tid&31, warp=tid>>5, nw=blockDim.x>>5;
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
__global__ void k_lm_head(float *logits, const float *emb, const float *x, int V_, int D_){
    int row=(blockIdx.x*blockDim.x+threadIdx.x)>>4, lane=threadIdx.x&15; if(row>=V_) return;
    const float *wr=emb+(size_t)row*D_; float acc=0;
    for(int c=lane;c<D_;c+=16) acc=fmaf(wr[c], x[c], acc);
    acc+=__shfl_down_sync(0xFFFFFFFFu,acc,8,16); acc+=__shfl_down_sync(0xFFFFFFFFu,acc,4,16);
    acc+=__shfl_down_sync(0xFFFFFFFFu,acc,2,16); acc+=__shfl_down_sync(0xFFFFFFFFu,acc,1,16);
    if(lane==0) logits[row]=acc;
}
static int argmax_cpu(const float *v, int n){ int bi=0; float bv=v[0]; for(int i=1;i<n;++i) if(v[i]>bv){bv=v[i];bi=i;} return bi; }

struct Blk { float *an,*q,*k,*v,*o,*al,*fn,*g,*u,*dn; };
static float *dup(const float *src, size_t n){ float *d; CUDA_CHECK(cudaMalloc(&d,n*sizeof(float))); CUDA_CHECK(cudaMemcpy(d,src,n*sizeof(float),cudaMemcpyHostToDevice)); return d; }

int main(int argc, char **argv){
    const char *stpath = argc>1 ? argv[1] : "/tmp/jeeves_bench/model.safetensors";
    std::vector<int> prompt; { std::string csv = argc>2 ? argv[2] : "359,4828,298,5330,331"; size_t s0=0; while(s0<csv.size()){ size_t c=csv.find(',',s0); prompt.push_back(atoi(csv.substr(s0,c==std::string::npos?std::string::npos:c-s0).c_str())); if(c==std::string::npos) break; s0=c+1; } }
    int steps = argc>3 ? atoi(argv[3]) : 8;

    int fd=open(stpath,O_RDONLY); if(fd<0){perror("open");return 1;} struct stat st; fstat(fd,&st); size_t fsz=st.st_size;
    uint8_t *map=(uint8_t*)mmap(nullptr,fsz,PROT_READ,MAP_PRIVATE,fd,0);
    uint64_t hlen=0; memcpy(&hlen,map,8);
    std::string hdr((char*)map+8, (size_t)hlen);
    size_t data_off = 8 + (size_t)hlen;

    auto find = [&](const std::string &name, size_t &numel)->const float* {
        std::string key = "\"" + name + "\"";
        size_t p = hdr.find(key); if(p==std::string::npos){ fprintf(stderr,"missing %s\n",name.c_str()); exit(2); }
        size_t sp = hdr.find("\"data_offsets\"", p);
        size_t lb = hdr.find('[', sp); size_t cm = hdr.find(',', lb); size_t rb = hdr.find(']', cm);
        size_t b0 = (size_t)atoll(hdr.substr(lb+1, cm-lb-1).c_str());
        size_t b1 = (size_t)atoll(hdr.substr(cm+1, rb-cm-1).c_str());
        numel = (b1-b0)/4;
        return (const float*)(map + data_off + b0);
    };
    size_t ntmp;
    const float *tok_emb_h = find("tok_emb.weight", ntmp);
    const float *lm_head_h = find("lm_head.weight", ntmp);
    const float *norm_h = find("norm.weight", ntmp);

    auto load_blk = [&](const std::string &pre)->Blk {
        Blk b; size_t n;
        b.an = dup(find(pre+".attn_norm.weight", n), D);
        b.q = dup(find(pre+".attention.q_proj.weight", n), (size_t)D*D);
        b.k = dup(find(pre+".attention.k_proj.weight", n), (size_t)KVH*HD*D);
        b.v = dup(find(pre+".attention.v_proj.weight", n), (size_t)KVH*HD*D);
        b.o = dup(find(pre+".attention.o_proj.weight", n), (size_t)D*D);
        b.al = dup(find(pre+".attention.alpha_logit", n), 1);
        b.fn = dup(find(pre+".ffn_norm.weight", n), D);
        b.g = dup(find(pre+".ffn.gate_proj.weight", n), (size_t)F*D);
        b.u = dup(find(pre+".ffn.up_proj.weight", n), (size_t)F*D);
        b.dn = dup(find(pre+".ffn.down_proj.weight", n), (size_t)D*F);
        return b;
    };
    std::vector<Blk> early(L_EARLY), late(L_LATE);
    for(int i=0;i<L_EARLY;i++) early[i] = load_blk("early_layers."+std::to_string(i));
    Blk loopb = load_blk("loop_block");
    for(int i=0;i<L_LATE;i++) late[i] = load_blk("late_layers."+std::to_string(i));

    float *d_tok = dup(tok_emb_h, (size_t)V*D);
    float *d_lm = dup(lm_head_h, (size_t)V*D);
    float *d_norm = dup(norm_h, D);
    munmap(map,fsz); close(fd);
    printf("XENO_JEEVES_LOADED V=%d D=%d H=%d KVH=%d HD=%d F=%d L=%d early=%d loop=%d late=%d loop_iters=%d\n",
           V,D,H,KVH,HD,F,L_EARLY+N_LOOP+L_LATE,L_EARLY,1,L_LATE,N_LOOP);

    float *h,*hn,*q,*k,*v,*o,*att,*proj,*gate,*up,*sw,*first_v,*loop_in,*scores,*hlog,*kc,*vc;
    CUDA_CHECK(cudaMalloc(&h,D*4)); CUDA_CHECK(cudaMalloc(&hn,D*4));
    CUDA_CHECK(cudaMalloc(&q,D*4)); CUDA_CHECK(cudaMalloc(&k,KVH*HD*4)); CUDA_CHECK(cudaMalloc(&v,KVH*HD*4));
    CUDA_CHECK(cudaMalloc(&o,D*4)); CUDA_CHECK(cudaMalloc(&att,D*4)); CUDA_CHECK(cudaMalloc(&proj,D*4));
    CUDA_CHECK(cudaMalloc(&gate,F*4)); CUDA_CHECK(cudaMalloc(&up,F*4)); CUDA_CHECK(cudaMalloc(&sw,F*4));
    CUDA_CHECK(cudaMalloc(&first_v,KVH*HD*4)); CUDA_CHECK(cudaMalloc(&loop_in,D*4));
    CUDA_CHECK(cudaMalloc(&scores,H*MAX_SEQ*4));
    CUDA_CHECK(cudaMalloc(&hlog,V*4));
    int n_slots = L_EARLY + N_LOOP + L_LATE;
    size_t nblk_tot = (size_t)n_slots*KVH*MAX_SEQ*HD;
    CUDA_CHECK(cudaMalloc(&kc,nblk_tot*4)); CUDA_CHECK(cudaMalloc(&vc,nblk_tot*4));
    std::vector<float> hl(V);
    int dbg_greedy=0; const char* envd=getenv("JEEVES_DEBUG"); if(envd && *envd) dbg_greedy=1;

    // Precompute alphas per block: sigmoid(alpha_logit)
    auto alpha_of = [&](const Blk &b){ float a; CUDA_CHECK(cudaMemcpy(&a,b.al,4,cudaMemcpyDeviceToHost)); return 1.0f/(1.0f+expf(-a)); };

    auto run_blk = [&](const Blk &b, int slot, int pos, bool first_blk, bool inject, const float *inject_from) {
        k_rmsnorm<<<1,256>>>(hn,h,b.an,D,EPS);
        k_gemv<<<(D+7)/8,256>>>(q,b.q,hn,D,D);
        k_gemv<<<(KVH*HD+7)/8,256>>>(k,b.k,hn,KVH*HD,D);
        k_gemv<<<(KVH*HD+7)/8,256>>>(v,b.v,hn,KVH*HD,D);
        if(first_blk){
            CUDA_CHECK(cudaMemcpy(first_v, v, KVH*HD*4, cudaMemcpyDeviceToDevice));
        } else {
            float sigma = alpha_of(b);
            k_vres<<<(KVH*HD+255)/256,256>>>(v,first_v,KVH*HD,sigma);
        }
        k_interleaved_rope<<<H,HD/2>>>(q,H,HD,pos,THETA);
        k_interleaved_rope<<<KVH,HD/2>>>(k,KVH,HD,pos,THETA);
        float *kcl = kc + (size_t)slot*KVH*MAX_SEQ*HD, *vcl = vc + (size_t)slot*KVH*MAX_SEQ*HD;
        k_gqa_attn<<<H,128>>>(att,q,kcl,vcl,scores,k,v,pos,H,KVH,HD,MAX_SEQ);
        k_gemv<<<(D+7)/8,256>>>(o,b.o,att,D,D);
        k_add<<<(D+255)/256,256>>>(h,o,D);
        k_rmsnorm<<<1,256>>>(hn,h,b.fn,D,EPS);
        k_gemv<<<(F+7)/8,256>>>(gate,b.g,hn,F,D);
        k_gemv<<<(F+7)/8,256>>>(up,b.u,hn,F,D);
        k_swiglu<<<(F+255)/256,256>>>(sw,gate,up,F);
        k_gemv<<<(D+7)/8,256>>>(proj,b.dn,sw,D,F);
        k_add<<<(D+255)/256,256>>>(h,proj,D);
        (void)inject; (void)inject_from;
    };

    auto step = [&](int tok, int pos)->int {
        k_embed<<<(D+255)/256,256>>>(h,d_tok,tok);
        int slot = 0;
        for(int i=0;i<L_EARLY;i++,slot++){
            run_blk(early[i], slot, pos, (i==0), false, nullptr);
        }
        // looped block with input injection
        CUDA_CHECK(cudaMemcpy(loop_in, h, D*4, cudaMemcpyDeviceToDevice));
        for(int it=0; it<N_LOOP; it++, slot++){
            run_blk(loopb, slot, pos, false, false, nullptr);
            if(it < N_LOOP-1) k_add<<<(D+255)/256,256>>>(h,loop_in,D);
        }
        for(int i=0;i<L_LATE;i++,slot++){
            run_blk(late[i], slot, pos, false, false, nullptr);
        }
        k_rmsnorm<<<1,256>>>(hn,h,d_norm,D,EPS);
        k_lm_head<<<(V+15)/16,256>>>(hlog,d_lm,hn,V,D);
        CUDA_CHECK(cudaMemcpy(hl.data(),hlog,(size_t)V*4,cudaMemcpyDeviceToHost));
        int am=argmax_cpu(hl.data(),V);
        if(dbg_greedy){ int top[5]; float tv[5]; for(int q=0;q<5;q++){top[q]=0; tv[q]=-1e30f; for(int i=0;i<V;i++){ if(hl[i]>tv[q]){ bool used=false; for(int r=0;r<q;r++) if(top[r]==i) used=true; if(!used){tv[q]=hl[i]; top[q]=i;} } } }
            printf("  pos=%d am=%d top:", pos, am); for(int q=0;q<5;q++) printf(" %d:%.4f", top[q], tv[q]); printf("\n"); }
        return am;
    };

    int plen = (int)prompt.size();
    int max_steps = steps; if(plen+max_steps-1 > MAX_SEQ) max_steps = MAX_SEQ-plen+1;
    int total = plen + max_steps - 1;
    int cur = prompt[0];
    printf("GENERATED:");
    for(int pos=0; pos<total; ++pos){
        if(pos<plen) cur = prompt[pos];
        int last = step(cur, pos);
        if(pos>=plen-1){ cur = last; printf(" %d",cur); fflush(stdout); }
    }
    printf("\n");

    // timed decode: reset state and replay prompt, warm 2, time ntimed
    CUDA_CHECK(cudaMemset(kc,0,nblk_tot*4)); CUDA_CHECK(cudaMemset(vc,0,nblk_tot*4));
    cur = prompt[0];
    for(int pos=0; pos<plen; ++pos){ cur = prompt[pos]; cur = step(cur, pos); }
    for(int w=0; w<2; ++w){ cur = step(cur, plen+w); }
    int ntimed = max_steps-1; if(ntimed<1) ntimed=1;
    if(plen+2+ntimed > MAX_SEQ) ntimed = MAX_SEQ-(plen+2);
    if(ntimed < 1){ printf("GPU_BENCH: too short\n"); return 0; }
    cudaEvent_t ev0,ev1; CUDA_CHECK(cudaEventCreate(&ev0)); CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0));
    for(int s=0; s<ntimed; ++s){ cur = step(cur, plen+2+s); }
    CUDA_CHECK(cudaEventRecord(ev1)); CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms=0; CUDA_CHECK(cudaEventElapsedTime(&ms,ev0,ev1));
    printf("GPU_BENCH: steps=%d decode_ms=%.3f tok_s=%.2f (B=%d)\n",ntimed,ms,(double)ntimed*1000.0/ms,plen+2+ntimed);
    return 0;
}
