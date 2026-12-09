#pragma once
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdexcept>
static NSString* source=@R"METAL(
#include <metal_stdlib>
using namespace metal;
struct Shape {uint m,k,n;};
kernel void gemm(device const float*a[[buffer(0)]],device const float*b[[buffer(1)]],device const float*bias[[buffer(2)]],device float*out[[buffer(3)]],constant Shape&s[[buffer(4)]],uint2 p[[thread_position_in_grid]]){
 if(p.y>=s.m||p.x>=s.n)return;float acc=0;for(uint k=0;k<s.k;k++)acc+=a[p.y*s.k+k]*b[k*s.n+p.x];out[p.y*s.n+p.x]=acc;
}
kernel void fused(device const float*a[[buffer(0)]],device const float*b[[buffer(1)]],device const float*bias[[buffer(2)]],device float*out[[buffer(3)]],constant Shape&s[[buffer(4)]],uint2 p[[thread_position_in_grid]]){
 if(p.y>=s.m||p.x>=s.n)return;float acc=0;for(uint k=0;k<s.k;k++)acc+=a[p.y*s.k+k]*b[k*s.n+p.x];out[p.y*s.n+p.x]=max(0.f,acc+bias[p.x]);
}
kernel void bias_add(device const float*in[[buffer(0)]],device const float*bias[[buffer(1)]],device float*out[[buffer(2)]],constant Shape&s[[buffer(3)]],uint p[[thread_position_in_grid]]){if(p<s.m*s.n)out[p]=in[p]+bias[p%s.n];}
kernel void relu(device const float*in[[buffer(0)]],device float*out[[buffer(1)]],constant Shape&s[[buffer(2)]],uint p[[thread_position_in_grid]]){if(p<s.m*s.n)out[p]=max(0.f,in[p]);}
)METAL";
struct MetalContext {
 id<MTLDevice>device;id<MTLCommandQueue>queue;id<MTLLibrary>lib;
 MetalContext(){device=MTLCreateSystemDefaultDevice();if(!device)throw std::runtime_error("GPU blocked: no Metal device");queue=[device newCommandQueue];NSError*err=nil;MTLCompileOptions*opts=[MTLCompileOptions new];opts.fastMathEnabled=NO;lib=[device newLibraryWithSource:source options:opts error:&err];if(!lib)throw std::runtime_error([[err description]UTF8String]);}
 id<MTLComputePipelineState> pipeline(NSString*name){NSError*err=nil;auto p=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&err];if(!p)throw std::runtime_error([[err description]UTF8String]);return p;}
};
