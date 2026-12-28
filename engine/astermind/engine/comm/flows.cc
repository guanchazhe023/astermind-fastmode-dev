// Dedicated PP link. External transfers are owned by the W41 network.
#include <algorithm>
#include <vector>
#include <array>
#include <cmath>
#include <limits>
#include <cstdint>
extern "C" int comm_allocate(int,int,const double*,const double*,double*);
using T=int64_t;
using namespace std;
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
