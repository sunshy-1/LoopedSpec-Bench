#include <algorithm>
#include <array>
#include <cstdint>
#include <deque>
#include <memory>
#include <queue>
#include <unordered_map>
#include <vector>

namespace {
constexpr int P=64, Q=4, DEPTH=P+Q;
struct Node {
    int start=0, len=0, count=0;
    std::array<int,Q> best{};
};
struct Edge {
    int token, parent;
    double weight;
};
struct Tree {
    std::deque<Node> nodes{Node{}};
    std::vector<int> text;
    std::unordered_map<uint64_t,int> links;
    std::array<int,DEPTH+1> active{};

    static uint64_t key(int n,int token) {
        return (uint64_t(uint32_t(n))<<32) | uint32_t(token);
    }
    int child(int u,int t) const {
        auto it=links.find(key(u,t));
        return it==links.end()?0:it->second;
    }
    void promote(int u,int v) {
        auto &a=nodes[u].best;
        int pos=0;
        while(pos<Q && a[pos]!=v && a[pos]) ++pos;
        auto better=[&](int x,int y) {
            if(!y) return true;
            if(nodes[x].count!=nodes[y].count) return nodes[x].count>nodes[y].count;
            return text[nodes[x].start]<text[nodes[y].start];
        };
        if(pos==Q) {
            if(!better(v,a[Q-1])) return;
            --pos;
        }
        a[pos]=v;
        while(pos>0 && better(v,a[pos-1])) {
            std::swap(a[pos-1],a[pos]); --pos;
        }
    }
    int make(int u,int start,int len,int count) {
        int v=int(nodes.size());
        nodes.push_back(Node{start,len,count,{}});
        links[key(u,text[start])]=v;
        return v;
    }
    void append(int t) {
        int end=int(text.size());
        text.push_back(t);
        for(int p=std::min(DEPTH,end+1);p>=1;--p) {
            int u=active[p-1], v=child(u,t);
            if(!v) v=make(u,end,1,0);
            ++nodes[v].count; promote(u,v); active[p]=v;
        }
    }
    void finish(const int *arr,int n) {
        int begin=int(text.size()), end=begin+n;
        text.insert(text.end(),arr,arr+n);
        for(int start=begin;start<end;++start) {
            int u=0, i=start, last=std::min(end,start+DEPTH);
            while(i<last) {
                int v=child(u,text[i]);
                if(!v) {
                    int w=make(u,i,last-i,1); promote(u,w); break;
                }
                Node &edge=nodes[v];
                int l=1;
                while(l<edge.len && i+l<last && text[edge.start+l]==text[i+l]) ++l;
                if(l<edge.len) {
                    int middle=make(u,edge.start,l,edge.count+1);
                    for(int &x:nodes[u].best) if(x==v) x=middle;
                    promote(u,middle);
                    edge.start+=l; edge.len-=l;
                    links[key(middle,text[edge.start])]=v; promote(middle,v);
                    if(i+l<last) {
                        int w=make(middle,i+l,last-i-l,1); promote(middle,w);
                    }
                    break;
                }
                i+=l; ++edge.count; promote(u,v); u=v;
            }
        }
    }
    struct Candidate {
        int node,offset,token,parent;
        double q,score;
        bool operator<(const Candidate &b) const {
            if(score!=b.score) return score<b.score;
            if(parent!=b.parent) return parent>b.parent;
            return token>b.token;
        }
    };
    void search(const int* s,int size,double &best_score,Edge* dest,int &written) const {
        if(text.empty()) return;
        for(int p=std::min(size,P);p>=1;--p) {
            if(std::min(Q,p)<=best_score) break;
            int u=0, off=0, i=size-p;
            while(i<size) {
                if(off==nodes[u].len) {
                    u=child(u,s[i]); off=0;
                    if(!u) break;
                }
                if(s[i]!=text[nodes[u].start+off]) break;
                ++i; ++off;
            }
            if(i!=size) continue;
            std::priority_queue<Candidate> queue;
            Edge edges[Q];
            int k=0,parent=-1;
            double total=0.0,score=1.0;
            while(k<std::min(Q,p)) {
                const Node &node=nodes[u];
                if(off<node.len) {
                    queue.push({u,off+1,text[node.start+off],parent,1.0,score});
                } else {
                    for(int v:node.best) {
                        if(!v) break;
                        double q=double(nodes[v].count)/node.count;
                        queue.push({v,1,text[nodes[v].start],parent,q,score*q});
                    }
                }
                if(queue.empty()) break;
                auto x=queue.top(); queue.pop();
                edges[k]={x.token,x.parent,x.q};
                parent=k++; u=x.node; off=x.offset;
                score=x.score; total+=score;
            }
            if(total>best_score) {
                best_score=total; written=k; std::copy_n(edges,k,dest);
            }
        }
    }
};
struct Index {Tree local,history;};
}
extern "C" {
Index* create_index() {return new Index();}
void free_index(Index* s) {delete s;}
void begin_prefix(Index* s,const int* ids,int n) {
    s->local=Tree{};
    for(int i=0;i<n;++i) s->local.append(ids[i]);
}
void append_token(Index* s,int t) {s->local.append(t);}
void finish_output(Index* s,const int* ids,int n) {s->history.finish(ids,n);}
int propose_suffix(Index* s,const int* ids,int n,Edge* out) {
    double best=0.0; int count=0;
    s->local.search(ids,n,best,out,count);
    s->history.search(ids,n,best,out,count);
    return count;
}
void lookup_spine(Index* s,const int* ids,int n,const int* spine,Edge* out,int* counts) {
    std::array<int,P+15> seq{};
    std::copy_n(ids,n,seq.begin());
    std::copy_n(spine,15,seq.begin()+n);
    for(int i=0;i<15;i++)
        counts[i]=propose_suffix(s,seq.data(),n+i,out+i*Q);
}
}
