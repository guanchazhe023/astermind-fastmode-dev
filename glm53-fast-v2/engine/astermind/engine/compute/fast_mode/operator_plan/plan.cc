// Scalar profiles only. No saved order, predecessor, layer plan, or aggregate latency.
#include <fstream>
#include <string>
#include <cstdint>
#include <vector>
#include <cassert>
#include "keys.h"
#include "policy.hpp"
using namespace std;
using T=int64_t;
struct Price {T host=0,device=0;};
Price operator+(Price a,Price b){return {a.host+b.host,a.device+b.device};}
struct Point{int h;array<Price,NKEYS> s{};};
struct Line{int n;vector<Point> v;};
static vector<Line> bank[4];
extern "C" int init_bank(const char* file,const char* policyfile){
 if(!policy::policy_init(policyfile,'F',0)) return -1;
 ifstream f(file);int m,n,h;string key;T u,t;int points=0;
 map<string,int> names;for(int i=0;i<NKEYS;i++)names[labels[i]]=i;
 for(auto& b:bank)b.clear();
 while(f>>m>>n>>h>>key>>u>>t){
   assert(m>=1&&m<=3&&u>=0&&t>=0);
   auto& b=bank[m];
   if(b.empty()||b.back().n!=n)b.push_back({n,{}});
   auto& v=b.back().v;
   if(v.empty()||v.back().h!=h){v.push_back({h,{}});points++;}
   v.back().s[names.at(key)]={u,t};
 }
 return points;
}
struct Lookup{
 const Point* p[4];double w[4];int count=0;
 void add(const Point& a,double f){if(f>0){p[count]=&a;w[count++]=f;}}
 void hist(const Line& l,double f,double h){
  auto& v=l.v;
  auto i=lower_bound(v.begin(),v.end(),h,[](auto& x,double y){return x.h<y;});
  if(i==v.end())add(v.back(),f);
  else if(i==v.begin()||i->h==h)add(*i,f);
  else{double r=(h-(i-1)->h)/(i->h-(i-1)->h);add(*(i-1),f*(1-r));add(*i,f*r);}
 }
 Lookup(int mode,int n,double h){
  const auto& v=bank[mode];
  auto i=lower_bound(v.begin(),v.end(),n,[](auto& x,double y){return x.n<y;});
  if(i==v.end()) hist(v.back(),1,h);
  else if(i==v.begin()||i->n==n)hist(*i,1,h);
  else{double r=double(n-(i-1)->n)/(i->n-(i-1)->n);hist(*(i-1),1-r,h);hist(*i,r,h);}
 }
 Price operator()(Scalar k)const{
  double u=0,t=0;
  for(int j=0;j<count;j++){auto a=p[j]->s[k];u+=w[j]*a.host;t+=w[j]*a.device;}
  return {T(u+.5),T(t+.5)};
 }
};
struct Node {const char* name; Price local; T comm; const char* owner;};
struct Stamp{
 T work=0,ready=0;
 void append(T duration,T release){work+=duration;ready=max(ready,release)+duration;}
 T end(T device,T host)const{return max(device+work,host+ready);}
};
struct Segment{
 T submit=0;Stamp local;
 void advance(T& a,T& b,T& h)const{b=local.end(b,h);a=b;h+=submit;}
};
struct OperatorPlan {
 Node nodes[32];int length=0;
 void op(const char* name,Price v,const char* owner=""){assert(length<32);nodes[length++]={name,v,0,owner};}
 void wire(const char* name,Price v,T t){assert(length<32&&v.device==0&&t==0);nodes[length++]={name,v,t,""};}
 Segment price(FILE* log,int layer,int& count)const{
  Segment s;
  for(int j=0;j<length;j++){
   auto& n=nodes[j];s.submit+=n.local.host;

   s.local.append(n.local.device,s.submit);
   if(log)fprintf(log,"%d,%d,%d,%s,%lld,%lld,%lld,%s\n",layer,j,j-1,n.name,(long long)n.local.host,(long long)n.local.device,(long long)n.comm,n.owner);
  }
  count+=length;
  return s;
 }
};
struct Query{T p,d,hp,hd,logits;};
// Schema from LLMServingSim legacy-modules. Split logical sites with one
// fused price have one owner and explicitly marked non-billed references.
extern "C" int estimate(const Query* row,int count,const T* wire,T sched,T stop,T* out,const int* flags,int dense,int split,int depth,int expand,const char* path){
 auto q=*row;assert(count==1&&depth==78&&dense==3&&split==38&&q.p+q.d<=8192);
 FILE* log=path?fopen(path,"w"):nullptr;
 if(path&&!log)return -1;
 if(log)fprintf(log,"layer,position,previous,operator,host_ps,device_ps,comm_ps,fused_owner\n");
 int n=q.p+q.d;
 double h=q.p?max(0.,.5*double(q.hp)/q.p-.5*q.p):double(q.hd)/q.d;
 Lookup x(q.p?2:1,n,h), head(1,max<T>(1,q.logits),1);
 auto special=policy::calculate(0,q.p,q.d,q.hp,q.hd,0);
 T expert=policy::expert(n);
 T ar=0,pp=0,ag=0,lm=0; // only host launch increments, service is external
 T a=0,b=0,host=0,stage=0;
 int made=0,nodes=0,charged=0,fullidx=0;
 auto eval=[&](OperatorPlan& p,int l){return p.price(log,l,nodes);};
 OperatorPlan begin;
 begin.op("embedding",x(head0_embedding));
 begin.wire("embedding_allreduce",x(head0_embedding_all_reduce),ar);
 eval(begin,-1).advance(a,b,host);
 // The only layer result storage lives on the stack of this call.
 Segment reusable[16];bool has[16]={};
 for(int l=0;l<depth;l++){
  bool fresh=flags[l],moe=l>=dense,first=l==0,entry=l==split;
  fullidx+=fresh;
  if(entry){
   stage=b;OperatorPlan send;
   send.wire("pp_hidden",x(pp_pp_0_to_1_hidden_states_lane_0),pp);
   send.wire("pp_residual",x(pp_pp_0_to_1_residual_lane_0),pp);
   eval(send,-2).advance(a,b,host);host=0;
   OperatorPlan recv;
   recv.wire("gather_hidden",x(head1_receive_hidden_states),ag);
   recv.wire("gather_residual",x(head1_receive_residual),ag);
   recv.op("copy_hidden",x(head1_receive_runner_copy_hidden_states));
   recv.op("copy_residual",x(head1_receive_runner_copy_residual));
   eval(recv,-3).advance(a,b,host);
  }
  int key=int(moe)+2*int(fresh)+4*int(first)+8*int(entry);
  if(expand==3){
   key=int(moe)+2*int(fresh);
   // The 2nd and 3rd dense layers must still pay the previous reduction.
   if(!moe&&!first){
    OperatorPlan carry;
    carry.wire("mlp_allreduce",x(index_input_all_reduce),ar);
    eval(carry,l).advance(a,b,host);
   }
  }
  if(expand==1||!has[key]){
   OperatorPlan p;
   // W41 places the preceding MLP reduction on entry, including after the PP transfer.
   if(!first)p.wire("mlp_allreduce",x(index_input_all_reduce),ar);
   p.op("layernorm",x(first?L0_input_norm:index_input_norm));
   p.op("mla_qkv_a_proj",x(index_attention_qkv_a));
   p.op("mla_a_layernorm",x(fresh?index_attention_norm_rope:share_attention_norm_rope));
   p.op("mla_b_proj",x(index_attention_q_b)+x(index_attention_q_absorb));
   p.op("rotary_emb",fresh?Price{}:x(share_attention_fused_q),fresh?"mla_a_layernorm+indexer_q_rope_quant":"");
   if(fresh){
    p.op("indexer_wq_b",x(index_attention_indexer_wq_b));
    p.op("indexer_wk_proj",x(index_attention_indexer_wk_weights));
    p.op("indexer_k_norm",{},"mla_a_layernorm");
    p.op("indexer_rope_emb",{},"mla_a_layernorm");
    p.op("indexer_q_rope_quant",x(index_attention_fused_q));
    auto idx=x(index_attention_indexer);idx.device=special.i;
    p.op("indexer",idx);
    p.op("indexer_glue",x(index_attention_concat_query));
   }
   auto att=x(first?L0_attention_sparse:entry?L38_attention_sparse:!moe?L1_attention_sparse:fresh?index_attention_sparse:share_attention_sparse);
   att.device=max<T>(1,att.device+special.a-x(index_attention_sparse).device);
   att=att+x(index_attention_v_up);
   if(!fresh)att=att+x(index_attention_concat_query);
   p.op("attention",att);
   p.op("o_proj",x(index_attention_o_proj));
   p.wire("attention_allreduce",x(index_attention_all_reduce),ar);
   p.op("layernorm",x(index_post_attention_norm));
   if(!moe){
    p.op("gate_up_proj",x(L1_mlp_gate_up));p.op("act_fn",x(L1_mlp_silu_mul));p.op("down_proj",x(L1_mlp_down));
   }else{
    auto m=x(index_mlp_routed);m.device=expert;
    p.op("moe",m+x(index_mlp_router)+x(index_mlp_route)+x(index_mlp_shared_gate_up)+x(index_mlp_shared_silu_mul)+x(index_mlp_shared_down)+x(index_mlp_shared_add));
   }
   reusable[key]=eval(p,l);has[key]=true;made++;
  }
  if(log)fprintf(log,"%d,-1,-1,role_%d,0,0,0,\n",l,key);
  reusable[key].advance(a,b,host);charged+=2-int(first);
 }
 OperatorPlan end;
 end.wire("mlp_allreduce",x(tail_final_all_reduce),ar);
 end.op("final_layernorm",x(tail_final_norm));
 if(q.logits){
  end.op("lm_head",head(logits_logits_row_select)+head(logits_lm_head_projection)+head(logits_lm_head));
  end.wire("logits_allgather",head(logits_lm_head_all_gather),lm);
  end.op("sampler",head(logits_target_sampler));
 }
 eval(end,-4).advance(a,b,host);
 if(log)fclose(log);
 assert(a>=b&&stage>0&&stage<b);
 out[0]=b+ar*157+pp*2+ag*2+lm;out[1]=b;out[2]=stage;out[3]=made;out[4]=nodes;out[5]=charged+2;out[6]=fullidx;
 return 1;
}
