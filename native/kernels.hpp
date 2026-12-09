#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <vector>
#include <stdexcept>
struct Shape { size_t m,k,n; };
inline Shape checkedShape(Shape s) {
 if(s.m<1||s.k<1||s.n<1||s.m>2048||s.k>2048||s.n>2048)throw std::invalid_argument("shape requires M,K,N in 1..2048");
 return s;
}
struct Input {
 Shape s; std::vector<float>a,b,bias;
 Input(Shape shape):s(checkedShape(shape)),a(s.m*s.k),b(s.k*s.n),bias(s.n) {
  uint32_t state=20261209;
  auto next=[&](){state^=state<<13;state^=state>>17;state^=state<<5;return (float(int(state%2001)-1000)/1000);};
  for(auto&x:a)x=next();for(auto&x:b)x=next();for(auto&x:bias)x=next();
 }
 size_t bytes()const{return (a.size()+b.size()+bias.size())*sizeof(float);}
};
inline std::vector<double> reference(const Input&i) {
 std::vector<double>out(i.s.m*i.s.n);
 for(size_t r=0;r<i.s.m;r++)for(size_t c=0;c<i.s.n;c++){
  double sum=0;for(size_t k=0;k<i.s.k;k++)sum+=double(i.a[r*i.s.k+k])*double(i.b[k*i.s.n+c]);
  out[r*i.s.n+c]=std::max(0.,sum+double(i.bias[c]));
 }return out;
}
class Cpu {
 const Input&i; bool fused; std::vector<float>gemm,biased;
 public: std::vector<float>out;size_t lastIterations=1;
 Cpu(const Input&input,bool fuse):i(input),fused(fuse),gemm(fuse?0:i.s.m*i.s.n),biased(fuse?0:i.s.m*i.s.n),out(i.s.m*i.s.n){}
 void execute(){auto&target=fused?out:gemm;
 // Row-contiguous accumulation is a real fp32 GEMM; the fused path writes its epilogue in place per row.
 for(size_t r=0;r<i.s.m;r++){
  float*row=target.data()+r*i.s.n;std::fill(row,row+i.s.n,0.f);
  for(size_t k=0;k<i.s.k;k++){float a=i.a[r*i.s.k+k];for(size_t c=0;c<i.s.n;c++)row[c]+=a*i.b[k*i.s.n+c];}
  if(fused)for(size_t c=0;c<i.s.n;c++)row[c]=std::max(0.f,row[c]+i.bias[c]);
 }
 if(!fused){for(size_t p=0;p<out.size();p++)biased[p]=gemm[p]+i.bias[p%i.s.n];for(size_t p=0;p<out.size();p++)out[p]=std::max(0.f,biased[p]);}
 }
 double run(){
 // Time a genuine batch so sub-clock-resolution kernels are not exported as 0ms.
 // Repeat count doubles until the batch spans >=0.1ms; report per invocation.
 lastIterations=1;
 for(;;){auto start=std::chrono::steady_clock::now();for(size_t j=0;j<lastIterations;++j){execute();std::atomic_signal_fence(std::memory_order_seq_cst);}
  double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
  if(ms>=0.1)return ms/double(lastIterations);
  lastIterations*=2;
 }
 }
};
