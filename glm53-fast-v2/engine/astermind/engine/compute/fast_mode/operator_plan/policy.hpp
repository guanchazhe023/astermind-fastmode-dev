// W41 GLM-5.3 H200 operator adapters. No GPU or network code in the cost model.
// This header is compiled into each layout's private DSO. Time is us internally.
#pragma once
#include <map>
#include <cmath>
#include <cstring>
#include <numeric>
#include <array>
#include <functional>
#include <algorithm>
namespace policy {
struct Key {double h,v;};
struct Line {
 int q;
 std::vector<Key> z;
 int cut=0;
 double value(double h,int a=0,int b=-1)const{
  if(b<0)b=int(z.size());
  if(a>=b)return 0.;
  auto end=z.begin()+b, it=std::lower_bound(z.begin()+a,end,h,[](const Key& k,double x){return k.h<x;});
  if(it==end)return (it-1)->v;
  if(it==z.begin()+a||it->h==h)return it->v;
  auto p=it-1;
  return ((it->h-h)*p->v+(h-p->h)*it->v)/(it->h-p->h);
 }
};
struct Table {
 std::vector<Line> keys;
 // Scalar coordinate, or two nested linear interpolations. No smoothing
 // across q+h=2048 for the indexer.
 double get(int n,double h,bool pi=false) const{
  auto at=[&](const Line& l){
   if(!pi)return l.value(h);
   double x=h;
   if(std::abs(n+h-2048)<512&&l.q<=2048&&n<=2048)x=std::max(0.,n+h-l.q);
   return n+h>2048?l.value(x,l.cut):l.value(x,0,l.cut);
  };
  if(n>0&&n<=int(keys.size())&&keys[n-1].q==n)return at(keys[n-1]);
  auto i=std::lower_bound(keys.begin(),keys.end(),n,[](const Line& a,int b){return a.q<b;});
  if(i==keys.end())return at(keys.back());
  if(i==keys.begin()||i->q==n)return at(*i);
  auto p=i-1;
  return (at(*p)*(i->q-n)+at(*i)*(n-p->q))/(i->q-p->q);
 }
};
struct Row {int q,h,r;};
struct Pack {int n=0;Row items[64];};
struct Cost {long long a=0,b=0,i=0,m=0;};
static Pack batch[16];
static std::map<std::string,Table> bank;
static std::map<std::string,std::vector<double>> coef;
static bool ep=false,conditional=false;
static char mode=0;
static const Table *pi,*di,*dl,*dt,*dp,*a,*ae,*as,*ag,*ad,*moe,*cv,*rm,*fill,*dm,*d2;
static const double *cta,*bound;
static inline long long to_ps(double x){return std::llround(x*1.e6);}
struct Fit{const Table *x[2],*h[2];const std::vector<double>* w[3];};
static Fit fit[3]; // A, I, M
extern "C" int policy_init(const char *path,int code,int wide){
 mode=0;
 conditional=false;
 if(code==0)return 0;
#ifdef W41_HAS_EP
 if(code=='G'&&wide){conditional=true;code='F';}
#endif
 if(!std::strchr("XRHF",code))return -1;
 ep=bool(wide);
 std::ifstream f(path);
 std::string key;
 int nt,nc;
 if(!(f>>key>>nt>>nc)||key!="W41OP2")return -2;
 bank.clear();coef.clear();
 for(int k=0;k<nt;k++){
  int n;
  if(!(f>>key>>n)||n<1)return -3;
  Table &t=bank[key];
  t.keys.resize(n);
  for(auto& l:t.keys){
   int j;
   if(!(f>>l.q>>j)||j<1||j>50000)return -4;
   l.z.resize(j);
   for(auto& v:l.z){
    if(!(f>>v.h>>v.v))return -5;
    if(v.h+l.q<=2048)l.cut++;
   }
  }
 }
 for(int k=0;k<nc;k++){
  int n;
  if(!(f>>key>>n)||n<=0||n>4096)return -6;
  auto& v=coef[key];v.resize(n);
  for(double& a:v)if(!(f>>a))return -7;
 }
 try{
  pi=&bank.at("PI");di=&bank.at("DI");dl=&bank.at("DL");dt=&bank.at("DT");dp=&bank.at("DP");
  dm=&bank.at("DM");d2=&bank.at("D2");
  a=&bank.at("A");ae=&bank.at("AE");as=&bank.at("BF");ag=&bank.at("EG");
  ad=&bank.at(ep?"ED":"TD");moe=&bank.at(ep?"EM":"TM");
  cv=&bank.at("CV");rm=&bank.at("REM");fill=&bank.at("FIL");
  if(coef.at("CTA").size()!=2049||coef.at("BOUND").size()!=3)return -9;
  cta=coef["CTA"].data();bound=coef["BOUND"].data();
  for(int op=0;op<3;op++){
   std::string id=std::string(ep?"e":"t")+"AIM"[op];
   for(int j=0;j<(op==2?1:2);j++){
    fit[op].x[j]=&bank.at("X"+id+"PD"[j]);
    fit[op].h[j]=&bank.at("H"+id+"PD"[j]);
   }
   for(int j=0;j<3;j++){
    auto k=id+"012"[j];
    fit[op].w[j]=coef.count(k)?&coef.at(k):nullptr;
   }
  }
 }catch(...){return -8;}
 mode=char(code);return 1;
}
extern "C" int policy_rows(const int32_t *v,int n){
 if(n<1||n>1024)return -1;
 for(auto& b:batch)b.n=0;
 for(int i=0;i<n;i++,v+=4){
  int j=v[0],d=v[1],q=v[2],h=v[3];
  if(j<0||j>=(ep?16:1)||q<1||h<0||h+q>262144||(d&&q>1))return -2;
  auto& b=batch[j];
  if(b.n==64)return -3;
  b.items[b.n++]={q,h,!h?3:(q>1?2:(d?0:1))};
 }
 // Match vLLM source packing. Preserve already correct slots, relocate the
 // misplaced ones stably by kind; do not blindly sort requests by length.
 for(auto& b:batch)if(b.n>=2){
  int count[4]={};
  for(int j=0;j<b.n;j++)count[b.items[j].r]++;
  int idx[64],k=0,expected=0;
  Row tmp[64];
  for(int j=0;j<b.n;j++){
   while(!count[expected])expected++;
   count[expected]--;
   if(b.items[j].r!=expected){idx[k]=j;tmp[k++]=b.items[j];}
  }
  int p=0;
  for(int r=0;r<4;r++)for(int j=0;j<k;j++)if(tmp[j].r==r)b.items[idx[p++]]=tmp[j];
 }
 return n;
}
inline double pairs(int q,double h){
 double t=std::max(0.,std::min(double(q),2048-h));
 return t*(2*h+t+1)*.5+(q-t)*2048;
}
// Score service depends on 256-key panels. In GLM H200 the small-batch
// cooperative TopK path has a separate floor determined by the longest
// nontrivial short row, even when another request is very long.
static double decode(const int* hs,int n,long long sum,bool mixed=false){
 int tiles=0,mx=0;
 for(int j=0;j<n;j++){
  int h=hs[j];tiles+=1+h/256;
  if(h>=2048&&h<16384)mx=std::max(mx,h);
 }
 double mean=double(sum)/n;
 if(n>8&&tiles>=92)return di->get(n,mean);
 double score=tiles>=32&&tiles<=64?dp->get(n,0):dl->get(n,tiles);
 if(n>8)return score+dt->get(n,mean);
 if(!mixed&&mx)return score+dt->get(n,mx);
 double select=0.;
 for(int j=0;j<n;j++)select+=(mixed?dm:dt)->get(n,hs[j]);
 return score+select/n;
}
// Long or nonuniform BF16 branch. The 132-entry heap is needed only for
// multiple prefill chunks. A single long chunk has its own measured surface.
static double bf(const Row* r,int count){
 if(count==1)return as->get(r[0].q,r[0].h);
 int n=0,kv=0;double sel=0.,sm[132]={};
 for(int i=0;i<count;i++){
  int q=r[i].q,h=r[i].h;n+=q;kv+=q+h;sel+=pairs(q,h);
  for(int x=h+1;x<=h+q;x++){
   double val=sm[0]+cta[std::min(x,2048)];
   int j=0;
   while(2*j+1<132){
    int c=2*j+1;if(c+1<132&&sm[c+1]<sm[c])c++;
    if(val<=sm[c])break;
    sm[j]=sm[c];j=c;
   }
   sm[j]=val;
  }
 }
 double core=std::max(*std::max_element(sm,sm+132)+.08,bound[0]+bound[1]*n+bound[2]*sel);
 double convert=cv->get(1,std::min(kv,262144))+std::max(0,kv-262144)*.000381;
 return core+fill->get(n,0)+rm->get(n,std::max(0.,sel/n-(n+1)*.5))+convert;
}
// Equal-budget transfers. All use the same offline 428 forward samples.
// R is nonnegative regression on physical work, H adds measured ratios.
// X is the uncorrected geometric interpolation, separate from the inherited
// deterministic-balanced EP kernel estimate used by --method=base.
static double cheap(int op,int d,int n,double h,double selected=-1,double kv=-1){
 const Fit& f=fit[op];
 if(mode=='X')return f.x[d]->get(n,h);
 double x[8]={1.},flop,bytes;int g=0;
 if(op==2){
  double assignments=8.*n/(ep?16:1),active=256*(1-std::pow(1.-8./256,n))/(ep?16:1);
  int tp=ep?1:8;
  flop=6*assignments*6144*2048/tp;
  bytes=active*(3.*6144*2048/tp)+4*assignments*(6144+2048/tp);
  x[2]=active;x[3]=assignments;
 }else if(!op){
  double sel;
  if(ep&&!d&&n>256){
   sel=selected>=0?selected:pairs(n,h);g=1;
   double hist=kv>=0?kv:h;
   x[2]=sel;x[3]=hist+n;x[4]=n;
   bytes=(hist+n)*656+n*4.*2048+sel*2*576;
  }else{
   sel=n*2048.;x[2]=n;x[3]=(n+131)/132;x[4]=n<=2;
   bytes=n*4.*2048+sel*656;
  }
  flop=2*sel*(ep?64:8)*(576+512);
 }else{
  bool is_d=d||n==1;
  double total=h+(is_d?1:n);
  double scored=n*total;
  double active=is_d?n*int(total>2048):n-std::max(0.,std::min(double(n),2048-h));
  g=is_d?2:int(active>0);
  bytes=128.*(n*32+(is_d?n:1)*total)+4*scored+4*n*2048.;
  flop=2*scored*32*128;
  x[2]=n;x[3]=active;x[4]=scored;x[5]=active*total;x[6]=total;x[7]=(n+131)/132;
 }
 x[1]=std::max(bytes/4.8e6,flop/1.978e9);
 assert(f.w[g]&&f.w[g]->size()<=8);
 double val=std::max(.01,std::inner_product(f.w[g]->begin(),f.w[g]->end(),x,0.));
 return mode=='H'?val*f.h[d]->get(n,h):val;
}
static inline long long expert(int n){return to_ps(mode=='F'?moe->get(n,0):cheap(2,0,n,0));}
static Cost calculate(int j,int p,int d,long long hp,long long hd,int tick){
 if(!p&&!d)return {};
 const auto& b=batch[j];auto row=b.items;
 // Scalar decode needs no packing IPC. For all other F inputs we keep the
 // true per-request coordinates, with the same tick offset as W41's span.
 double aa=0.,bb=0.,ii=0.;
 if(mode=='F'){
  if(!p){
   int hs[64];
   if(d==1)hs[0]=int(hd)+tick;
   else{
    assert(b.n==d);
    for(int k=0;k<d;k++)hs[k]=row[k].h+tick;
   }
   aa=(!ep&&d==2)?d2->get(1,std::min(hs[0],hs[1])):ad->get(d,double(hd+1LL*tick*d)/d);
   ii=decode(hs,d,hd+tick*d);
  }else{
   assert(!tick&&b.n>0);
   int ds=0,hs[64];long long sum=0;
   for(int k=0;k<b.n;k++){
    auto x=row[k];
    if(x.q==1){hs[ds++]=x.h;sum+=x.h;}
    else ii+=pi->get(x.q,x.h,true);
   }
   if(ds)ii+=decode(hs,ds,sum,ds<b.n);
   if(!ep){
    if(ds==b.n&&ds==2)aa=d2->get(1,std::min(hs[0],hs[1]));
    else aa=ds==b.n?ad->get(ds,double(sum)/ds):a->get(p+d,0);
   }
   else{
    int m=0,q=row[0].q;
    if(q<=256)while(m<b.n&&row[m].q==q)m++;
    if(m)aa=q==1?ad->get(m,0):(m>1?ag->get(q,m):ae->get(q,row[0].h));
    if(m<b.n){
     double tail=bf(row+m,b.n-m);
     if(m&&d)bb=tail;else aa+=tail;
    }
   }
  }
 }else{
  double h=p?std::max(0.,double(hp)/p*.5-p*.5):0.;
  double hist=d?double(hd+1LL*tick*d)/d:0.;
  double sel=0,kv=0;
  if(p){
   if(mode=='X')ii=cheap(1,0,p,h);
   else for(int k=0;k<b.n;k++){
    auto x=row[k];if(x.r==0)continue;
    sel+=pairs(x.q,x.h);kv+=x.h;ii+=cheap(1,0,x.q,x.h);
   }
  }
  if(d)ii+=cheap(1,1,d,hist);
  if(!ep)aa=cheap(0,!p,p+d,p?h:hist);
  else{
   if(d)aa=cheap(0,1,d,hist);
   if(p)(d?bb:aa)=cheap(0,0,p,h,sel,kv);
  }
 }
 return {to_ps(aa),to_ps(bb),to_ps(ii),0};
}
extern "C" int policy_preview(const int64_t* input,int tick,int64_t* output){
 if(!mode)return -1;
 int n=0,nr=ep?16:1;
 for(int j=0;j<nr;j++)n+=std::max<int>(1,input[5*j]+input[5*j+1]);
 auto m=expert(n);
#ifdef W41_HAS_EP
 if(conditional)m=seeded::latest;
#endif
 for(int j=0;j<nr;j++){
  auto x=input+5*j;
  auto v=calculate(j,x[0],x[1],x[2],x[3],tick);
  output[4*j]=v.a;output[4*j+1]=v.b;output[4*j+2]=v.i;output[4*j+3]=m;
 }
 return nr;
}
} // namespace policy
