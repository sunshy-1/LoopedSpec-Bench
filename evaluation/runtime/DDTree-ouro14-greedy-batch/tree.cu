#if defined(__CUDACC__)
#define FN __device__ __forceinline__
#define API extern "C" __global__
#if defined(DDTREE_SIM)
#define CHECK(x) do { if (!(x)) __builtin_trap(); } while (0)
#else
#define CHECK(x) do { if (!(x)) asm volatile("trap;"); } while (0)
#endif
#else
#define FN inline
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif
#define CHECK(x) do { if (!(x)) __builtin_trap(); } while (0)
#endif
using I = long long;
using U = unsigned long long;
using Byte = unsigned char;
constexpr int N=16, K=15;

struct Scores {
    const float *v, *z;
    FN float operator[](int j) const { return v[j]-z[j/K]; }
};
struct Candidate { double score; U key; int depth, rank, parent; };
FN Candidate first(int parent, int depth, U prefix, double score, Scores lp) {
    return {score + double(lp[(depth-1)*K]), prefix | (1ull << (4*(K-depth))),
            depth,0,parent};
}
FN bool better(double a,U ka,double b,U kb) { return a>b || (a==b && ka<kb); }
FN Candidate sibling(Candidate x,Scores lp) {
    if (x.rank == K-1) { x.parent=-1; return x; }
    int offset=(x.depth-1)*K+x.rank;
    x.score=(x.score-double(lp[offset]))+double(lp[offset+1]);
    x.key+=1ull<<(4*(K-x.depth));
    ++x.rank;
    return x;
}
FN void clear_old(int lane,int step,Byte* mask,int before,int after) {
    int lo = before<after ? before : after;
    int hi = before<after ? after : before;
    for(int k=lo*N+lane;k<hi*N;k+=step) mask[k]=Byte(after>before);
    if(before && before!=after) {
        for(int k=lane;k<N*N;k+=step) {
            int at = ((k>>4)+1)*before-N+(k&15);
            if(at<lo*N) mask[at]=1;
        }
    }
}
FN void ink_row(int i,int bits,int depth,int prefix,int* paths,int* lags,int* lengths){
    lengths[i]=prefix+depth+1;
    int j=0;
    #pragma unroll
    for(int x=0;x<N;x++) {
        if(bits & (1<<x)){
            paths[i*N+j]=x;
            lags[i*N+depth-j]=x;
            ++j;
        }
    }
    for(;j<N;++j){paths[i*N+j]=0;lags[i*N+j]=depth-j;}
}
API void expand(const float* raw,const float* z,const I* ids,const I* seed,const int* prefix,
                I* tokens,I* pos,int* parents,Byte* mask,int* prev,int capacity,
                int* paths,int* lags,int* lens,int ink,int* ancestors) {
    int batch=blockIdx.y;
    raw+=batch*K*K; z+=batch*K; ids+=batch*K*K; seed+=batch;
    int origin=0;
    if (!ink) for(int i=0;i<batch;i++)origin+=prefix[i]+N;
    prefix+=batch; tokens+=batch*N; pos+=batch*N; parents+=batch*N;
    mask+=origin*N;prev+=batch;paths+=batch*N*N;
    if(ink){lags+=batch*N*N;lens+=batch*N;}
    ancestors+=batch*N;
    int base=*prefix, width=base+N;
    CHECK(base>=0 && width<=capacity);
    Scores lp={raw,z};
#if defined(__CUDACC__)
    const int lane=threadIdx.x;
    constexpr unsigned ALL=0xffffffffu;
    Candidate c={0,0,0,0,-1};
    if(lane==0)c=first(0,1,0,0,lp);
    int bits=lane==0, depth=0, parent=-1, offset=0;
    for(int i=1; i<N; ++i){
        double score=c.parent<0 ? -1.7976931348623157e308 : c.score;
        U key=c.parent<0 ? ~0ull : c.key;
        int src=lane;
        #pragma unroll
        for (int step=8;step>0;step>>=1) {
            double s=__shfl_xor_sync(ALL,score,step);
            U k=__shfl_xor_sync(ALL,key,step);
            int p=__shfl_xor_sync(ALL,src,step);
            if (better(s,k,score,key)) {score=s;key=k;src=p;}
        }
        int p=__shfl_sync(ALL,src,0);
        int d=__shfl_sync(ALL,c.depth,p);
        int r=__shfl_sync(ALL,c.rank,p);
        int past=__shfl_sync(ALL,bits,p);
        if(lane==i) {
            CHECK(p<i && d>=1 && d<=K);
            bits=past | (1<<i);
            depth=d;
            parent=p;
            offset=(d-1)*K+r;
        }
        if (i<K) {
            if(lane==p)c=sibling(c,lp);
            if(lane==i)c=first(i,d+1,key,score,lp);
        }
    }
    if(lane<N){
        ancestors[lane]=bits;
        parents[lane]=parent;
        pos[lane]=base+depth;
        tokens[lane]=lane ? ids[offset] : *seed;
    }
    if(ink){
        if(lane<N)ink_row(lane,bits,depth,base,paths,lags,lens);
        return;
    }
    int old=width;
    __syncwarp(ALL);
    int row=lane>>1, b=__shfl_sync(ALL,bits,row);
    int start=(row+1)*width-N+(lane&1)*8;
    #pragma unroll
    for(int j=0;j<8;++j)mask[start+j]=(b>>((lane&1)*8+j))&1;
    if(lane==0)*prev=width;
#else
    int *anc=ancestors; anc[0]=1;
    tokens[0]=*seed; pos[0]=base; parents[0]=-1;
    Candidate frontier[N]={};
    frontier[0]=first(0,1,0,0,lp);
    for(int i=1;i<N;++i){
        int p=-1;
        for(int j=0;j<i;++j) {
            auto a=frontier[j];
            if(a.parent>=0 && (p<0 || better(a.score,a.key,frontier[p].score,frontier[p].key))) p=j;
        }
        CHECK(p>=0);
        Candidate w=frontier[p];
        tokens[i]=ids[(w.depth-1)*K+w.rank];
        pos[i]=base+w.depth;
        parents[i]=p;
        anc[i]=anc[p]|(1<<i);
        if(i<K){
            frontier[p]=sibling(w,lp);
            frontier[i]=first(i,w.depth+1,w.key,w.score,lp);
        }
    }
    if(ink){
        for(int i=0;i<N;++i)ink_row(i,anc[i],int(pos[i]-base),base,paths,lags,lens);
        return;
    }
    clear_old(0,1,mask,*prev,width);
    for(int row=0;row<N;++row)for(int j=0;j<N;++j)
        mask[(row+1)*width-N+j]=(anc[row]>>j)&1;
    *prev=width;
#endif
}

API void ink_pages(const int* paths,const int* prefix,const int* table,const I* slots,
                   int capacity,int* pages,const I* req,int stride,int rows) {
    int batch=blockIdx.y/N;
    paths+=batch*N*N; prefix+=batch;slots+=batch*N;
    pages+=batch*N*capacity;req+=batch;
    CHECK(*prefix>=0 && *prefix+N<=capacity && *req>=0 && *req<rows && stride>=capacity);
    const int* old_pages=table+(*req)*stride;
#if defined(__CUDACC__)
    int row=blockIdx.y%N, col=blockIdx.x*blockDim.x+threadIdx.x;
    if(col>=capacity) return;
#else
    for(int row=0;row<N;++row)
    for(int col=0;col<capacity;++col)
#endif
    {
        int j=col-*prefix;
        pages[row*capacity+col]=j<0 ? old_pages[col] : int(slots[paths[row*N+(j<K?j:K)]]);
    }
}

API void follow(const int* parents,const int* anc,const I* tokens,const I* pred,I* path,
                int* count,I* output,I* bonus,I* last) {
#if defined(__CUDACC__)
    int batch=blockIdx.y;
    parents+=batch*N;anc+=batch*N;tokens+=batch*N;pred+=batch*N;
    path+=batch*N;count+=batch;output+=batch*N;bonus+=batch;last+=batch;
    int i=threadIdx.x;
    constexpr unsigned all=0xffffffffu;
    bool edge=i==0 || (i<N && tokens[i]==pred[parents[i]]);
    unsigned edges=__ballot_sync(all,edge);
    bool hit=i<N && ((anc[i]&edges)==unsigned(anc[i]));
    unsigned hits=__ballot_sync(all,hit);
    int n=__popc(hits), leaf=31-__clz(hits);
    if(i<N){
        if(hit){
            int rank=__popc(hits & ((1u<<i)-1));
            path[rank]=i;
            if(rank)output[rank-1]=tokens[i];
        }
        if(i>=n){ path[i]=i;output[i]=0; }
        if(i==0){
            *count=n; *last=leaf; *bonus=pred[leaf]; output[n-1]=pred[leaf];
        }
    }
#else
    unsigned edges=1;
    for(int i=1;i<N;i++)if(tokens[i]==pred[parents[i]])edges|=(1u<<i);
    int leaf=0,n=1;
    path[0]=0;
    for(int i=1;i<N;i++)if((anc[i]&edges)==unsigned(anc[i])){
        path[n]=i; output[n-1]=tokens[i]; leaf=i; ++n;
    }
    for(int i=n;i<N;i++){path[i]=i;output[i]=0;}
    output[n-1]=pred[leaf]; *count=n; *bonus=pred[leaf]; *last=leaf;
#endif
}

FN void column(unsigned* base,int pitch,int col,const I* slots,const I* path,int n,I bound) {
    for(int j=1;j<n;++j) {
        int src=int(path[j]);
        if(src==j) continue;
        CHECK(src>j && src<N);
        I dstrow=slots ? slots[j] : j, srcrow=slots ? slots[src] : src;
        CHECK(dstrow>=0 && dstrow<bound && srcrow>=0 && srcrow<bound);
        base[dstrow*pitch+col]=base[srcrow*pitch+col];
    }
}
API void compact_kv(const U* bases,const I* strides,const I* slots,const I* path,
                    const int* count,int layers,I bound,unsigned* hidden,int hpitch) {
    int batch=blockIdx.y;
    slots+=batch*N;path+=batch*N;count+=batch;hidden+=batch*N*hpitch;
    if (*count<=1 || path[*count-1]==*count-1) return;
#if defined(__CUDACC__)
    int l=blockIdx.x;
    int lane=threadIdx.x, step=blockDim.x;
    if(l>=layers){
        int col=(l-layers)*step+lane;
        if(col<hpitch)column(hidden,hpitch,col,nullptr,path,*count,N);
        return;
    }
#else
    for(int col=0;col<hpitch;++col)column(hidden,hpitch,col,nullptr,path,*count,N);
    int lane=0,step=1;
    for (int l=0;l<layers;++l)
#endif
    {
        CHECK(strides[l]>0 && strides[l]%4==0 && (bases[l]&3)==0);
        int pitch=int(strides[l]/4);
        for(int col=lane;col<pitch;col+=step)
            column(reinterpret_cast<unsigned*>(bases[l]),pitch,col,slots,path,*count,bound);
    }
}
API void compact_hidden(unsigned* data,int pitch,const I* path,const int* count) {
    if (*count<=1 || path[*count-1]==*count-1) return;
#if defined(__CUDACC__)
    const int col=blockIdx.x*blockDim.x+threadIdx.x;
    if (col<pitch)
#else
    for(int col=0;col<pitch;++col)
#endif
        column(data,pitch,col,nullptr,path,*count,N);
}
