#include "kernels.hpp"
#include <cassert>
#include <iostream>
int main(){
 for(Shape s:std::vector<Shape>{{0,1,1},{1,0,1},{1,1,0},{2049,1,1},{SIZE_MAX/2+1,2,1}}){
  bool rejected=false;try{Input bad(s);}catch(const std::invalid_argument&){rejected=true;}assert(rejected);
 }

 // Hand-computed rectangular GEMM and broadcast bias; negative outputs exercise ReLU.
 Input i({2,3,2});i.a={1,-2,3,4,0,-1};i.b={2,1,-1,3,4,-2};i.bias={-3,2};
 const std::vector<double>expected={13,0,1,8};assert(reference(i)==expected);
 for(bool f:{false,true}){Cpu c(i,f);for(int repeat=0;repeat<5;repeat++){c.run();for(size_t p=0;p<expected.size();p++)assert(c.out[p]==expected[p]);}}
 // Changing input must affect both genuine GEMM paths; no fixed-output fixture.
 i.a[0]=2;const auto ref=reference(i);assert(ref!=expected);
 for(bool f:{false,true}){Cpu c(i,f);c.run();for(size_t p=0;p<ref.size();p++)assert(c.out[p]==ref[p]);}
 for(Shape s:std::vector<Shape>{{1,1,1},{3,17,5},{31,7,33},{64,129,7}}){Input x(s);auto r=reference(x);for(bool f:{false,true}){Cpu c(x,f);c.run();for(size_t p=0;p<r.size();p++)assert(std::abs(c.out[p]-r[p])<=1e-4*(1+std::abs(r[p])));}}
 std::cout<<"hand arithmetic, input sensitivity, repeated writes and tail shapes passed\n";
}
