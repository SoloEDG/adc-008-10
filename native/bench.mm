#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "kernels.hpp"
#include <iostream>
#include <memory>

#include <iomanip>
#include <stdexcept>
#include <sstream>
#include <sys/resource.h>
#include <sys/utsname.h>
#include "metal_core.hpp"
class Gpu {
 MetalContext&ctx;bool fused;uint32_t dims[3];id<MTLBuffer>a,b,bias,g,t,y;id<MTLComputePipelineState>p,add,relu;
 public:std::vector<float>out;size_t lastIterations=1;
 Gpu(MetalContext&c,const Input&i,bool f):ctx(c),fused(f),dims{uint32_t(i.s.m),uint32_t(i.s.k),uint32_t(i.s.n)},out(i.s.m*i.s.n){
  auto dev=ctx.device;a=[dev newBufferWithBytes:i.a.data() length:i.a.size()*4 options:MTLResourceStorageModeShared];b=[dev newBufferWithBytes:i.b.data() length:i.b.size()*4 options:MTLResourceStorageModeShared];bias=[dev newBufferWithBytes:i.bias.data() length:i.bias.size()*4 options:MTLResourceStorageModeShared];y=[dev newBufferWithLength:out.size()*4 options:MTLResourceStorageModeShared];if(!f){g=[dev newBufferWithLength:out.size()*4 options:MTLResourceStorageModeShared];t=[dev newBufferWithLength:out.size()*4 options:MTLResourceStorageModeShared];}p=ctx.pipeline(f?@"fused":@"gemm");add=ctx.pipeline(@"bias_add");relu=ctx.pipeline(@"relu");if(!a||!b||!bias||!y||(!f&&(!g||!t)))throw std::runtime_error("Metal buffer allocation failed");
 }
 double run(){@autoreleasepool{auto cmd=[ctx.queue commandBuffer];auto enc=[cmd computeCommandEncoder];[enc setComputePipelineState:p];[enc setBuffer:a offset:0 atIndex:0];[enc setBuffer:b offset:0 atIndex:1];[enc setBuffer:bias offset:0 atIndex:2];[enc setBuffer:fused?y:g offset:0 atIndex:3];[enc setBytes:dims length:sizeof(dims) atIndex:4];[enc dispatchThreads:MTLSizeMake(dims[2],dims[0],1) threadsPerThreadgroup:MTLSizeMake(8,8,1)];[enc endEncoding];
 if(!fused){enc=[cmd computeCommandEncoder];[enc setComputePipelineState:add];[enc setBuffer:g offset:0 atIndex:0];[enc setBuffer:bias offset:0 atIndex:1];[enc setBuffer:t offset:0 atIndex:2];[enc setBytes:dims length:sizeof(dims) atIndex:3];[enc dispatchThreads:MTLSizeMake(out.size(),1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];[enc endEncoding];enc=[cmd computeCommandEncoder];[enc setComputePipelineState:relu];[enc setBuffer:t offset:0 atIndex:0];[enc setBuffer:y offset:0 atIndex:1];[enc setBytes:dims length:sizeof(dims) atIndex:2];[enc dispatchThreads:MTLSizeMake(out.size(),1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];[enc endEncoding];}
 [cmd commit];[cmd waitUntilCompleted];if(cmd.status!=MTLCommandBufferStatusCompleted)throw std::runtime_error([[cmd.error description]UTF8String]);double ms=(cmd.GPUEndTime-cmd.GPUStartTime)*1000.;if(ms<=0)throw std::runtime_error("GPU timestamps unavailable");std::copy((float*)y.contents,(float*)y.contents+out.size(),out.begin());return ms;}}
};
struct Stats {std::vector<double>samples;std::vector<size_t>iterations;double error=0,scaled=0,checksum=0;bool valid=true;};
template<class Runner> Stats measure(Runner&r,const std::vector<double>&ref,int reps){Stats s;for(int j=0;j<3;j++)r.run();for(int j=0;j<reps;j++){s.samples.push_back(r.run());s.iterations.push_back(r.lastIterations);for(size_t p=0;p<ref.size();p++){double e=std::abs(double(r.out[p])-ref[p]);s.error=std::max(s.error,e);s.scaled=std::max(s.scaled,e/(1+std::abs(ref[p])));if(!std::isfinite(r.out[p])||e>1e-4*(1+std::abs(ref[p])))s.valid=false;}}for(float v:r.out)s.checksum+=v;return s;}
void writeStats(const Stats&s,size_t bytes,int passes){auto sorted=s.samples;std::sort(sorted.begin(),sorted.end());std::cout<<"{\"samplesMs\":[";for(size_t j=0;j<s.samples.size();j++){if(j)std::cout<<',';std::cout<<s.samples[j];}std::cout<<"],\"medianMs\":"<<(sorted.size()%2?sorted[sorted.size()/2]:(sorted[sorted.size()/2-1]+sorted[sorted.size()/2])/2)<<",\"bufferBytes\":"<<bytes<<",\"passes\":"<<passes<<",\"maxAbsError\":"<<s.error<<",\"maxScaledError\":"<<s.scaled<<",\"batchIterations\":[";for(size_t j=0;j<s.iterations.size();++j){if(j)std::cout<<',';std::cout<<s.iterations[j];}std::cout<<"]}";}
int main(int argc,char**argv){@autoreleasepool{try{
 std::string backend="cpu";int reps=9;std::vector<Shape>shapes{{32,64,48},{127,65,131},{256,256,256}};
 for(int j=1;j<argc;j++){std::string arg=argv[j];if(j+1>=argc)throw std::runtime_error("expected option value");std::string value=argv[++j];if(arg=="--backend")backend=value;else if(arg=="--repeats"){size_t end;reps=std::stoi(value,&end);if(end!=value.size()||reps<2||reps>1000)throw std::runtime_error("repeats must be 2..1000");}else if(arg=="--shape"){std::istringstream ss(value);long m,k,n;char a,b;if(!(ss>>m>>a>>k>>b>>n)||a!=','||b!=','||!ss.eof()||m<1||k<1||n<1||m>2048||k>2048||n>2048)throw std::runtime_error("shape requires M,K,N in 1..2048");shapes={{size_t(m),size_t(k),size_t(n)}};}else throw std::runtime_error("unknown option: "+arg);}
 if(backend!="cpu"&&backend!="metal")throw std::runtime_error("backend must be cpu or metal");
 std::unique_ptr<MetalContext>ctx;if(backend=="metal")ctx=std::make_unique<MetalContext>();
 utsname env;uname(&env);std::cout<<std::setprecision(10)<<"{\"schemaVersion\":1,\"backend\":\""<<backend<<"\",\"device\":\""<<(ctx?[ctx->device.name UTF8String]:env.machine)<<"\",\"compiler\":\""<<__clang_version__<<"\",\"os\":\""<<env.sysname<<" "<<env.release<<"\",\"seed\":20261209,\"warmups\":3,\"repeats\":"<<reps<<",\"timingScope\":\""<<(ctx?"GPU command buffer; uploads, compilation and readback excluded":"CPU repeated kernel batch wall time per invocation (batch >=0.1ms); allocation excluded")<<"\",\"memoryScope\":\"logical tensor buffer bytes per execution, not allocator peak; reference excluded\",\"results\":[";
 bool valid=true;for(size_t j=0;j<shapes.size();j++){Input i(shapes[j]);auto ref=reference(i);Stats u,f;
 if(ctx){ {Gpu r(*ctx,i,false);u=measure(r,ref,reps);} {Gpu r(*ctx,i,true);f=measure(r,ref,reps);} }
 else{ {Cpu r(i,false);u=measure(r,ref,reps);} {Cpu r(i,true);f=measure(r,ref,reps);} }
 valid&=u.valid&&f.valid;if(j)std::cout<<',';std::cout<<"{\"m\":"<<i.s.m<<",\"k\":"<<i.s.k<<",\"n\":"<<i.s.n<<",\"valid\":"<<(u.valid&&f.valid?"true":"false")<<",\"checksum\":"<<f.checksum<<",\"unfused\":";writeStats(u,i.bytes()+i.s.m*i.s.n*12,3);std::cout<<",\"fused\":";writeStats(f,i.bytes()+i.s.m*i.s.n*4,1);std::cout<<'}';}
 rusage usage;getrusage(RUSAGE_SELF,&usage);std::cout<<"],\"processPeakRssBytes\":"<<usage.ru_maxrss<<"}\n";return valid?0:2;
 }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}}
