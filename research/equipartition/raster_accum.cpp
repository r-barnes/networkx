// Research prototype: unit flow accumulation on an implicit D8 raster.
// Build: g++ -O3 -std=c++17 -Wall -Wextra raster_accum.cpp -o raster_accum
// Native-endian uint64 totals, one unsigned byte per direction (0..7, 8 outlet).
#include <array>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fcntl.h>
#include <fstream>
#include <unordered_map>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

template<class T> struct Mapping {
    int fd;
    size_t bytes;
    T* data;
    Mapping(const std::string& path, size_t n, bool create) : bytes(n*sizeof(T)) {
        fd = open(path.c_str(), create ? O_RDWR|O_CREAT|O_EXCL : O_RDONLY, 0600);
        if (fd < 0) throw std::runtime_error("open failed: "+path);
        struct stat st{};
        if ((create && ftruncate(fd, bytes)) ||
            (!create && (fstat(fd,&st) || uint64_t(st.st_size)!=bytes))) {
            close(fd);
            throw std::runtime_error("incorrect file size: "+path);
        }
        void* p=mmap(nullptr,bytes,create ? PROT_READ|PROT_WRITE : PROT_READ,MAP_SHARED,fd,0);
        if (p==MAP_FAILED) {close(fd); throw std::runtime_error("mmap failed");}
        data=static_cast<T*>(p);
    }
    ~Mapping(){munmap(data,bytes);close(fd);}
    void sync(){if(msync(data,bytes,MS_SYNC)) throw std::runtime_error("msync failed");}
    Mapping(const Mapping&)=delete;
};

constexpr int dr[8]={-1,-1,0,1,1,1,0,-1};
constexpr int dc[8]={0,1,1,1,0,-1,-1,-1};
constexpr uint64_t NONE=std::numeric_limits<uint64_t>::max();

struct Grid {
    uint64_t h,w,n;
    Grid(uint64_t rows,uint64_t cols):h(rows),w(cols),n(rows*cols){
        if(!h||!w||h>UINT32_MAX/w||n>UINT32_MAX)
            throw std::runtime_error("raster must contain 1..UINT32_MAX cells");
    }
    uint64_t neighbor(uint64_t v,int d) const {
        int64_t r=v/w,c=v%w;
        r+=dr[d]; c+=dc[d];
        if(r<0||c<0||uint64_t(r)>=h||uint64_t(c)>=w) return NONE;
        return uint64_t(r)*w+c;
    }
    uint64_t next_child(const uint8_t* dirs,uint64_t v,int start) const {
        const bool top=v<w,bottom=v>=n-w,left=v%w==0,right=v%w==w-1;
        for(int d=start;d<8;++d){
            if((top&&dr[d]<0)||(bottom&&dr[d]>0)||(left&&dc[d]<0)||(right&&dc[d]>0))continue;
            uint64_t c=v+int64_t(dr[d])*int64_t(w)+dc[d];
            if(dirs[c]==((d+4)&7))return c;
        }
        return NONE;
    }
};

void generate(const Grid& g,const std::string& path) {
    Mapping<uint8_t> dirs(path,g.n,true);
    std::vector<double> prev(g.w),row(g.w);
    uint64_t state=123456789;
    for(uint64_t r=0;r<g.h;++r){
        for(uint64_t c=0;c<g.w;++c){
            state^=state<<13;state^=state>>7;state^=state<<17;
            row[c]=double(r+c)+0.45*double(state>>11)/9007199254740992.0;
            uint64_t v=r*g.w+c;
            if(!v){dirs.data[v]=8;continue;}
            double best=-1;int dir=-1;
            if(r){best=row[c]-prev[c];dir=0;}
            if(c&&row[c]-row[c-1]>best){best=row[c]-row[c-1];dir=6;}
            if(r&&c&&(row[c]-prev[c-1])/std::sqrt(2.)>best)dir=7;
            dirs.data[v]=dir;
        }
        prev.swap(row);
    }
    dirs.sync();
}

// Stackless postorder: incoming direction identifies the next sibling.
// The new files are zero-filled; completed children add their count and
// mass to their parent. Unit contribution ensures counts fit uint32_t.
void accumulate(const Grid& g,const std::string& dirpath,const std::string& outpath,
                const std::string& scratchpath) {
    Mapping<uint8_t> dirs(dirpath,g.n,false);
    uint64_t root=NONE;
    for(uint64_t v=0;v<g.n;++v){
        if(dirs.data[v]==8){if(root!=NONE)throw std::runtime_error("multiple outlets");root=v;}
        else if(dirs.data[v]>=8)throw std::runtime_error("invalid direction");
    }
    if(root==NONE)throw std::runtime_error("missing outlet");
    Mapping<uint64_t> total(outpath,g.n,true);
    Mapping<uint32_t> count(scratchpath,g.n,true);
    // Unlink scratch immediately: remains mapped until close, even on errors.
    if(unlink(scratchpath.c_str()))throw std::runtime_error("cannot unlink scratch");
    uint64_t v=root,seen=0,max_weight=0;
    int start=0;
    while(true){
        uint64_t c=g.next_child(dirs.data,v,start);
        if(c!=NONE){v=c;start=0;continue;}
        uint64_t a=uint64_t(count.data[v])+1;
        uint64_t b=total.data[v]+a;
        total.data[v]=b;
        if(a>max_weight)max_weight=a;
        ++seen;
        if(v==root)break;
        int d=dirs.data[v];
        uint64_t p=g.neighbor(v,d);
        if(p==NONE)throw std::runtime_error("invalid parent");
        count.data[p]+=a;
        total.data[p]+=b;
        v=p;
        start=((d+4)&7)+1;
    }
    if(seen!=g.n)throw std::runtime_error("not a single-outlet tree");
    total.sync();
    std::cout<<"root="<<root<<" cells="<<seen<<" W="<<total.data[root]
             <<" max_weight="<<max_weight<<'\n';
}

// A tile boundary portal is a cell whose downstream edge leaves its tile
// (or the outlet). Its local baseline ignores inflow from other tiles.
// Crossing an internal path of l cells maps (a,B) to (a,B+l*a).
struct Portal {
    uint64_t a=0,b=0,next=NONE;
    uint32_t length=0,indegree=0;
};
using Portals=std::unordered_map<uint64_t,Portal>;

struct Tile {
    const Grid& g;
    const uint8_t* dirs;
    uint64_t r0,c0,h,w,n;
    std::vector<uint32_t> parent,order;
    std::vector<uint8_t> degree;
    std::vector<uint64_t> a,b;
    static constexpr uint32_t OUT=UINT32_MAX;
    Tile(const Grid& grid,const uint8_t* d,uint64_t r,uint64_t c,uint64_t side,const uint32_t* local_sources)
        :g(grid),dirs(d),r0(r),c0(c),h(std::min(side,g.h-r)),w(std::min(side,g.w-c)),
         n(h*w),parent(n,OUT),degree(n,0),a(n,1),b(n,0){
        order.reserve(n);
        for(uint32_t v=0;v<n;++v){
            uint64_t x=global(v);
            if(local_sources)a[v]=local_sources[x];
            int dir=dirs[x];
            if(dir==8)continue;
            if(dir>=8)throw std::runtime_error("invalid direction");
            uint64_t p=g.neighbor(x,dir);
            if(p==NONE)throw std::runtime_error("invalid parent");
            uint32_t u=local(p);
            parent[v]=u;
            if(u!=OUT)++degree[u];
        }
    }
    uint64_t global(uint32_t v) const {return (r0+v/w)*g.w+c0+v%w;}
    uint32_t local(uint64_t v) const {
        uint64_t r=v/g.w,c=v%g.w;
        if(r<r0||r>=r0+h||c<c0||c>=c0+w)return OUT;
        return (r-r0)*w+c-c0;
    }
    template<class F> void incoming(F visit) const {
        for(uint32_t v=0;v<n;++v){
            uint64_t r=v/w,c=v%w;
            if(r&&r+1<h&&c&&c+1<w)continue;
            uint64_t x=global(v);
            for(int d=0;d<8;++d){
                uint64_t u=g.neighbor(x,d);
                if(u!=NONE&&local(u)==OUT&&dirs[u]==((d+4)&7))visit(v,u);
            }
        }
    }
    void solve(){
        for(uint32_t v=0;v<n;++v)if(!degree[v])order.push_back(v);
        for(size_t i=0;i<order.size();++i){
            uint32_t v=order[i],p=parent[v];
            b[v]+=a[v];
            if(p!=OUT){
                a[p]+=a[v];b[p]+=b[v];
                if(!--degree[p])order.push_back(p);
            }
        }
        if(order.size()!=n)throw std::runtime_error("cycle inside tile");
    }
};

void tiled_accumulate(const Grid& g,const std::string& dirpath,const std::string& outpath,
                      uint64_t side,const char* localpath=nullptr){
    if(!side||side>65535)throw std::runtime_error("invalid tile size");
    Mapping<uint8_t> dirs(dirpath,g.n,false);
    std::unique_ptr<Mapping<uint32_t>> local;
    uint64_t source_total=g.n;
    if(localpath){
        local=std::make_unique<Mapping<uint32_t>>(localpath,g.n,false);
        source_total=0;
        for(uint64_t v=0;v<g.n;++v)source_total+=local->data[v];
        if(source_total>UINT64_MAX/g.n)throw std::runtime_error("conservative uint64 mass bound exceeded");
    }
    const uint32_t* local_sources=local ? local->data : nullptr;
    Portals portals;
    uint64_t root=NONE;
    // Pass 1: local baselines and outgoing path-length transfers.
    for(uint64_t r=0;r<g.h;r+=side)for(uint64_t c=0;c<g.w;c+=side){
        Tile tile(g,dirs.data,r,c,side,local_sources);
        tile.solve();
        std::vector<uint32_t> exit(tile.n),length(tile.n);
        for(auto it=tile.order.rbegin();it!=tile.order.rend();++it){
            uint32_t v=*it,p=tile.parent[v];
            if(p==Tile::OUT){
                exit[v]=v;length[v]=1;
                auto& portal=portals[tile.global(v)];
                portal.a=tile.a[v];portal.b=tile.b[v];
                if(dirs.data[tile.global(v)]==8){
                    if(root!=NONE)throw std::runtime_error("multiple outlets");
                    root=tile.global(v);
                }
            }else{
                exit[v]=exit[p];length[v]=length[p]+1;
            }
        }
        tile.incoming([&](uint32_t v,uint64_t u){
            auto& portal=portals[u];
            if(portal.next!=NONE)throw std::runtime_error("duplicate portal edge");
            portal.next=tile.global(exit[v]);portal.length=length[v];
        });
    }
    if(root==NONE)throw std::runtime_error("missing outlet");
    // Solve the much smaller portal graph using linear transfer maps.
    for(auto& [v,p]:portals){
        if(v==root){
            if(p.next!=NONE)throw std::runtime_error("invalid outlet");
        }else{
            auto it=portals.find(p.next);
            if(it==portals.end())throw std::runtime_error("missing portal destination");
            ++it->second.indegree;
        }
    }
    std::vector<uint64_t> queue;
    queue.reserve(portals.size());
    for(auto& [v,p]:portals)if(!p.indegree)queue.push_back(v);
    for(size_t i=0;i<queue.size();++i){
        const Portal& p=portals.at(queue[i]);
        if(p.next==NONE)continue;
        Portal& to=portals.at(p.next);
        to.a+=p.a;to.b+=p.b+uint64_t(p.length)*p.a;
        if(!--to.indegree)queue.push_back(p.next);
    }
    if(queue.size()!=portals.size()||portals.at(root).a!=source_total)
        throw std::runtime_error("not a single-outlet tree");
    // Pass 2: seed the true inflows and write each tile's exact totals.
    Mapping<uint64_t> total(outpath,g.n,true);
    for(uint64_t r=0;r<g.h;r+=side)for(uint64_t c=0;c<g.w;c+=side){
        Tile tile(g,dirs.data,r,c,side,local_sources);
        tile.incoming([&](uint32_t v,uint64_t u){
            const Portal& p=portals.at(u);
            tile.a[v]+=p.a;tile.b[v]+=p.b;
        });
        tile.solve();
        for(uint64_t rr=0;rr<tile.h;++rr)
            std::copy_n(tile.b.data()+rr*tile.w,tile.w,total.data+(r+rr)*g.w+c);
    }
    if(total.data[root]!=portals.at(root).b)throw std::runtime_error("root total mismatch");
    total.sync();
    std::cout<<"root="<<root<<" cells="<<g.n<<" W="<<total.data[root]
             <<" max_weight="<<source_total<<" portals="<<portals.size()<<'\n';
}

// Write a raster of component IDs without constructing vertex sets. Cut
// roots receive IDs 1..q-1 in file order; the outlet component is zero.
template<class T> void label(const Grid& g,const uint8_t* dirs,uint64_t root,
                            const std::unordered_map<uint64_t,uint32_t>& cuts,
                            const std::string& path) {
    Mapping<T> out(path,g.n,true);
    uint64_t v=root,seen=0,found=0;
    int start=0;
    while(true){
        uint64_t c=g.next_child(dirs,v,start);
        if(c!=NONE){
            auto it=cuts.find(c);
            if(it!=cuts.end()){out.data[c]=it->second;++found;}
            else out.data[c]=out.data[v];
            v=c;start=0;continue;
        }
        ++seen;
        if(v==root)break;
        int d=dirs[v];
        v=g.neighbor(v,d);
        if(v==NONE)throw std::runtime_error("invalid parent");
        start=((d+4)&7)+1;
    }
    if(seen!=g.n||found!=cuts.size())throw std::runtime_error("invalid tree or cut roots");
    out.sync();
}

void label_raster(const Grid& g,const std::string& dirpath,const std::string& cutpath,
                  const std::string& outpath,uint64_t root) {
    Mapping<uint8_t> dirs(dirpath,g.n,false);
    if(root>=g.n||dirs.data[root]!=8)throw std::runtime_error("invalid root");
    std::ifstream input(cutpath);
    if(!input)throw std::runtime_error("cannot open cut roots");
    std::unordered_map<uint64_t,uint32_t> cuts;
    uint64_t v;
    while(input>>v){
        if(v>=g.n||v==root||!cuts.emplace(v,cuts.size()+1).second)
            throw std::runtime_error("invalid or duplicate cut root");
    }
    if(!input.eof())throw std::runtime_error("invalid cut file");
    if(cuts.size()<=UINT8_MAX)label<uint8_t>(g,dirs.data,root,cuts,outpath);
    else if(cuts.size()<=UINT16_MAX)label<uint16_t>(g,dirs.data,root,cuts,outpath);
    else label<uint32_t>(g,dirs.data,root,cuts,outpath);
}

int main(int argc,char** argv){
    try{
        if(argc<5)throw std::runtime_error("generate ROWS COLS DIR | accumulate ROWS COLS DIR TOTAL SCRATCH | tiled ROWS COLS DIR TOTAL TILE_SIDE | label ROWS COLS DIR CUTS LABELS ROOT");
        Grid g(std::stoull(argv[2]),std::stoull(argv[3]));
        std::string mode=argv[1];
        if(mode=="generate"&&argc==5)generate(g,argv[4]);
        else if(mode=="accumulate"&&argc==7)accumulate(g,argv[4],argv[5],argv[6]);
        else if(mode=="tiled"&&(argc==7||argc==8))tiled_accumulate(g,argv[4],argv[5],std::stoull(argv[6]),argc==8?argv[7]:nullptr);
        else if(mode=="label"&&argc==8)label_raster(g,argv[4],argv[5],argv[6],std::stoull(argv[7]));
        else throw std::runtime_error("invalid command");
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
