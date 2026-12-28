// Split directions, common W41 progressive filling solver. Flow times in ps.
// Equivalent co-started cross-ISL lanes may be represented by one row of
// multiplicity m: demand coefficient m, service time of ONE lane, all m drain together.
#include <cassert>
#include <algorithm>
#include <vector>
#include <array>
#include <cmath>
#include <limits>
#include <cstdint>
extern "C" int comm_allocate(int,int,const double*,const double*,double*);
using T=int64_t;
using namespace std;
static constexpr T never=INT64_MAX/2;
struct Flow{T start,size,gw,cell;};
extern "C" int solve_external(const Flow *f,T n,T *out,T *stats,double cap){
    // unit: seconds and bytes for rate calculation; event timestamps in ps
    vector<T> active;
    vector<double> remaining(n);
    vector<double> capacity,demands,rates;
    vector<array<int,4>> path;
    T next=0,now=0;
    T busy=0;
    vector<int> keys;
    while(next<n || !active.empty()){
        if(active.empty()){if(f[next].start<now)return -1;now=f[next].start;}
        while(next<n && f[next].start==now){
            if(f[next].size<=0)return -2;
            remaining[next]=f[next].size;active.push_back(next);
            stats[0]++;stats[1]+=f[next].size;
            next++;
        }
        int m=active.size();
        stats[2]=max(stats[2],T(m));stats[3]++;
        if(m>1)stats[4]++;
        keys.clear();path.clear();
        auto index=[&](int k){
            auto it=find(keys.begin(),keys.end(),k);
            if(it==keys.end()){keys.push_back(k);return int(keys.size()-1);}
            return int(it-keys.begin());
        };
        for(int j:active){
            const Flow&a=f[j];
            path.push_back({index(0),index(100000+a.gw),index(200000+a.cell/8),index(300000+a.cell)});
        }
        int w=keys.size();
        demands.assign(w*m,0.);rates.resize(m);capacity.assign(w,cap);
        for(int i=0;i<m;i++)for(auto k:path[i])demands[i*w+k]=1;
        if(comm_allocate(m,w,capacity.data(),demands.data(),rates.data()))return -3;
        T dt=next<n?f[next].start-now:never;
        double tot=0;
        for(int i=0;i<m;i++){
            if(rates[i]<=0)return -4;
            tot+=rates[i];
            dt=min(dt,max<T>(1,T(ceil(remaining[active[i]]/rates[i]*1e12-1e-7))));
        }
        if(tot>cap*1.000000001||dt<=0)return -5;
        if(m>1){stats[5]+=dt;stats[6]+=m*dt;}
        busy+=dt;
        now+=dt;
        int kept=0;
        for(int i=0;i<m;i++){
            T k=active[i];remaining[k]-=rates[i]*(double(dt)/1e12);
            if(remaining[k]<-cap*1.01e-12)return -6;
            if(remaining[k]<1e-7){out[k]=now;stats[7]+=f[k].size;}
            else active[kept++]=k;
        }
        active.resize(kept);
    }
    stats[8]=busy;
    return 0;
}
extern "C" T solve_isl(const T *times,int ranks,int multiplicity,T *stats){
    // Before entry, W41 provided the traffic service time on an isolated link.
    // The ISL on either directional path has capacity 400 Gbit/s. Other ports are
    // dedicated at 900 Gbit/s and cannot bind. Solve each direction independently.
    T total=0;
    for(int j=0;j<ranks;j++)total+=times[j]*multiplicity;
    if(!total)return 0;
    vector<double> work(times,times+ranks),rates(ranks),weight(ranks,multiplicity);
    const double cap=1.;
    int k=ranks;
    double elapsed=0;
    while(k>0){
        if(comm_allocate(k,1,&cap,weight.data(),rates.data()))return -1;
        double dt=numeric_limits<double>::infinity();
        for(int j=0;j<k;j++)dt=min(dt,work[j]/rates[j]);
        elapsed+=dt;
        int p=0;
        for(int j=0;j<k;j++){
            work[j]-=dt*rates[j];
            if(work[j]>0.0001)work[p++]=work[j];
        }
        if(p==k)return -2;
        stats[0]++;stats[1]+=k*multiplicity>1;
        k=p;
    }
    stats[2]+=ranks*multiplicity;
    if(abs(elapsed-total)>max(1.,total*1.e-12))return -3;
    return total;
}
