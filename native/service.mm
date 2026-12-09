#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <CommonCrypto/CommonDigest.h>
#include "kernels.hpp"
#include "metal_core.hpp"
#include <array>
#include <condition_variable>
#include <deque>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <set>
#include <sstream>
#include <thread>
#include <sys/resource.h>

using Clock=std::chrono::steady_clock;
struct Request {std::string id;std::vector<float> x;Clock::time_point accepted;};
static float replayValue(size_t id,size_t k){return float(int((id*17+k*13)%101)-50)/50.f;}
static double millis(Clock::duration d){return std::chrono::duration<double,std::milli>(d).count();}
static double percentile(std::vector<double> v,double q){if(v.empty())return 0;std::sort(v.begin(),v.end());return v[size_t(q*(v.size()-1))];}
static bool validId(const std::string& s){if(s.empty()||s.size()>80)return false;for(unsigned char c:s)if(!std::isalnum(c)&&c!='-'&&c!='_')return false;return true;}
static std::string hexDigest(const unsigned char* digest){std::ostringstream out;out<<std::hex<<std::setfill('0');for(size_t i=0;i<CC_SHA256_DIGEST_LENGTH;++i)out<<std::setw(2)<<int(digest[i]);return out.str();}
static std::string sha256(const std::string& data){unsigned char digest[CC_SHA256_DIGEST_LENGTH];CC_SHA256(data.data(),CC_LONG(data.size()),digest);return hexDigest(digest);}

int main(int argc,char**argv){@autoreleasepool{try{
 std::string mode="stdin",trace="";size_t maxBatch=16,maxQueued=256;bool summaryOnly=false,verify=false;
 for(int i=1;i<argc;++i){std::string key=argv[i];if(key=="--summary-only"){summaryOnly=true;continue;}if(key=="--verify"){verify=true;continue;}
  if(i+1>=argc)throw std::runtime_error("option needs value: "+key);std::string value=argv[++i];
  if(key=="--mode")mode=value;else if(key=="--trace")trace=value;
  else if(key=="--batch")maxBatch=std::stoul(value);else if(key=="--queue")maxQueued=std::stoul(value);
  else throw std::runtime_error("unknown option: "+key);
 }
 if((mode!="stdin"&&mode!="replay")||(mode=="replay"&&trace!="burst"&&trace!="sparse")||maxBatch<1||maxBatch>32||maxQueued<1||maxQueued>100000)throw std::runtime_error("invalid service configuration");
 MetalContext ctx;auto pipeline=ctx.pipeline(@"fused");Input model({1,64,32});
 id<MTLBuffer> a=[ctx.device newBufferWithLength:maxBatch*64*4 options:MTLResourceStorageModeShared];
 id<MTLBuffer> b=[ctx.device newBufferWithBytes:model.b.data() length:model.b.size()*4 options:MTLResourceStorageModeShared];
 id<MTLBuffer> bias=[ctx.device newBufferWithBytes:model.bias.data() length:model.bias.size()*4 options:MTLResourceStorageModeShared];
 id<MTLBuffer> y=[ctx.device newBufferWithLength:maxBatch*32*4 options:MTLResourceStorageModeShared];
 if(!a||!b||!bias||!y)throw std::runtime_error("Metal allocation failed");
 std::string modelBytes((const char*)model.b.data(),model.b.size()*sizeof(float));modelBytes.append((const char*)model.bias.data(),model.bias.size()*sizeof(float));
 const std::string modelDigest=sha256(modelBytes);
 const size_t ownedMetal=(size_t)a.allocatedSize+(size_t)b.allocatedSize+(size_t)bias.allocatedSize+(size_t)y.allocatedSize;
 size_t sampledDevicePeak=ctx.device.currentAllocatedSize,queuePeak=0;std::mutex queueMutex,outputMutex;std::condition_variable cv;
 std::deque<Request> queue;std::set<std::string> seen;bool done=false;size_t accepted=0,rejected=0,completed=0,failed=0,batches=0;double maxError=0;
 std::vector<double> latency,waits,gpuSamples;std::vector<size_t> batchSizes;
 CC_SHA256_CTX inputHash;CC_SHA256_Init(&inputHash);std::string tracePrefix=mode+":"+trace+":v1\n";CC_SHA256_Update(&inputHash,tracePrefix.data(),CC_LONG(tracePrefix.size()));
 auto emit=[&](const std::string& line){std::lock_guard<std::mutex> lock(outputMutex);std::cout<<line<<'\n'<<std::flush;};
 auto reject=[&](const std::string&id,const std::string&reason){++rejected;emit("{\"type\":\"reject\",\"id\":\""+id+"\",\"reason\":\""+reason+"\"}");};
 auto submit=[&](std::string id,std::vector<float> x){
  if(!validId(id)){reject("", "invalid_id");return;}
  if(x.size()!=64){reject(id,"invalid_vector_length");return;}
  for(float v:x)if(!std::isfinite(v)){reject(id,"nonfinite_vector");return;}
  if(seen.count(id)){reject(id,"duplicate_id");return;}
  std::lock_guard<std::mutex> lock(queueMutex);
  if(queue.size()>=maxQueued){reject(id,"queue_full");return;}
  CC_SHA256_Update(&inputHash,id.data(),CC_LONG(id.size()));const char separator='\0';CC_SHA256_Update(&inputHash,&separator,1);CC_SHA256_Update(&inputHash,x.data(),CC_LONG(x.size()*sizeof(float)));
  seen.insert(id);queue.push_back({std::move(id),std::move(x),Clock::now()});++accepted;queuePeak=std::max(queuePeak,queue.size());cv.notify_one();
 };
 std::thread worker([&](){@autoreleasepool{
  bool deviceFailed=false;
  for(;;){
   std::vector<Request> group;
   {std::unique_lock<std::mutex> lock(queueMutex);cv.wait(lock,[&]{return done||!queue.empty();});if(queue.empty()&&done)break;
    while(!queue.empty()&&group.size()<maxBatch){group.push_back(std::move(queue.front()));queue.pop_front();}}
   auto start=Clock::now();for(auto& req:group)waits.push_back(millis(start-req.accepted));
   if(deviceFailed){for(auto& req:group){emit("{\"type\":\"failure\",\"id\":\""+req.id+"\",\"reason\":\"device_failed\"}");++failed;}continue;}
   try{
    auto* in=(float*)a.contents;for(size_t r=0;r<group.size();++r)std::copy(group[r].x.begin(),group[r].x.end(),in+r*64);
    uint32_t dims[3]={uint32_t(group.size()),64,32};
    auto cmd=[ctx.queue commandBuffer];auto enc=[cmd computeCommandEncoder];
    [enc setComputePipelineState:pipeline];[enc setBuffer:a offset:0 atIndex:0];[enc setBuffer:b offset:0 atIndex:1];
    [enc setBuffer:bias offset:0 atIndex:2];[enc setBuffer:y offset:0 atIndex:3];
    [enc setBytes:dims length:sizeof(dims) atIndex:4];
    [enc dispatchThreads:MTLSizeMake(32,group.size(),1) threadsPerThreadgroup:MTLSizeMake(8,8,1)];
    [enc endEncoding];[cmd commit];[cmd waitUntilCompleted];
    if(cmd.status!=MTLCommandBufferStatusCompleted)throw std::runtime_error("command_failed");
    double gpuMs=(cmd.GPUEndTime-cmd.GPUStartTime)*1000.;if(gpuMs<=0)throw std::runtime_error("gpu_timestamp_unavailable");gpuSamples.push_back(gpuMs);batchSizes.push_back(group.size());++batches;
    auto* out=(float*)y.contents;std::vector<std::array<float,32>> outputs(group.size());
    for(size_t r=0;r<group.size();++r)std::copy_n(out+r*32,32,outputs[r].begin());
    auto end=Clock::now();
    sampledDevicePeak=std::max(sampledDevicePeak,(size_t)ctx.device.currentAllocatedSize);
    if(verify){std::vector<double> errors(group.size());
     for(size_t r=0;r<group.size();++r){
      double error=0;for(size_t n=0;n<32;++n){double ref=model.bias[n];for(size_t k=0;k<64;++k)ref+=double(group[r].x[k])*model.b[k*32+n];
       ref=std::max(0.,ref);error=std::max(error,std::abs(double(outputs[r][n])-ref)/(1+std::abs(ref)));}
      errors[r]=error;maxError=std::max(maxError,error);
     }
     for(double error:errors)if(error>1e-4)throw std::runtime_error("numeric_mismatch");
    }
    for(size_t r=0;r<group.size();++r){
     latency.push_back(millis(end-group[r].accepted));++completed;
     if(!summaryOnly){std::ostringstream line;line<<std::setprecision(9)<<"{\"type\":\"result\",\"id\":\""<<group[r].id<<"\",\"status\":\"completed\",\"latencyMs\":"<<latency.back()<<",\"queueWaitMs\":"<<millis(start-group[r].accepted)<<",\"output\":[";
      for(size_t n=0;n<32;++n){if(n)line<<',';line<<outputs[r][n];}line<<"]}";emit(line.str());}
    }
   }catch(const std::exception& e){deviceFailed=true;for(auto& req:group){emit("{\"type\":\"failure\",\"id\":\""+req.id+"\",\"reason\":\""+e.what()+"\"}");++failed;}}
  }
 }});
 auto measurementStart=Clock::now();
 if(mode=="replay"){
  size_t count=trace=="burst"?128:20;double step=trace=="burst"?.025:1.0;auto origin=Clock::now();
  for(size_t i=0;i<count;++i){std::this_thread::sleep_until(origin+std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double,std::milli>(i*step)));
   std::vector<float> x(64);for(size_t k=0;k<64;++k)x[k]=replayValue(i,k);submit("r"+std::to_string(i),std::move(x));}
 }else{
  std::string line;while(std::getline(std::cin,line)){@autoreleasepool{
   NSData* data=[[NSString stringWithUTF8String:line.c_str()] dataUsingEncoding:NSUTF8StringEncoding];
   NSError* err=nil;id obj=data?[NSJSONSerialization JSONObjectWithData:data options:0 error:&err]:nil;
   if(![obj isKindOfClass:[NSDictionary class]]){reject("","invalid_json");continue;}
   id rawId=[obj objectForKey:@"id"],rawVector=[obj objectForKey:@"vector"];
   if(![rawId isKindOfClass:[NSString class]]||![rawVector isKindOfClass:[NSArray class]]){reject("","invalid_request");continue;}
   std::string idText=[rawId UTF8String];std::vector<float> x;
   for(id v in (NSArray*)rawVector){if(![v isKindOfClass:[NSNumber class]]){x.clear();break;}x.push_back([v floatValue]);}
   submit(std::move(idText),std::move(x));
  }}
 }
 {std::lock_guard<std::mutex> lock(queueMutex);done=true;}cv.notify_one();worker.join();auto measurementEnd=Clock::now();
 rusage usage;getrusage(RUSAGE_SELF,&usage);
 double durationMs=millis(measurementEnd-measurementStart);unsigned char inputDigestBytes[CC_SHA256_DIGEST_LENGTH];CC_SHA256_Final(inputDigestBytes,&inputHash);
 std::ostringstream report;report<<std::setprecision(10)<<"{\"type\":\"report\",\"mode\":\""<<mode<<"\",\"trace\":\""<<(mode=="replay"?trace:"stdin")<<"\",\"device\":\""<<[ctx.device.name UTF8String]<<"\",\"seed\":20261209,\"traceVersion\":1,\"modelSha256\":\""<<modelDigest<<"\",\"inputSha256\":\""<<hexDigest(inputDigestBytes)<<"\",\"maxBatch\":"<<maxBatch<<",\"queueLimit\":"<<maxQueued<<",\"accepted\":"<<accepted<<",\"rejected\":"<<rejected<<",\"completed\":"<<completed<<",\"failed\":"<<failed<<",\"batches\":"<<batches<<",\"maxQueued\":"<<queuePeak<<",\"durationMs\":"<<durationMs<<",\"throughputPerSecond\":"<<(durationMs>0?completed*1000./durationMs:0)<<",\"p50LatencyMs\":"<<percentile(latency,.5)<<",\"p95LatencyMs\":"<<percentile(latency,.95)<<",\"p99LatencyMs\":"<<percentile(latency,.99)<<",\"p95QueueWaitMs\":"<<percentile(waits,.95)<<",\"p50GpuMs\":"<<percentile(gpuSamples,.5)<<",\"verified\":"<<(verify?"true":"false")<<",\"maxScaledError\":";
 if(verify)report<<maxError;else report<<"null";
 report<<",\"ownedMetalPeakBytes\":"<<ownedMetal<<",\"sampledDevicePeakBytes\":"<<std::max(sampledDevicePeak,(size_t)ctx.device.currentAllocatedSize)<<",\"processPeakRssBytes\":"<<usage.ru_maxrss;
 auto appendDoubles=[&](const char* name,const std::vector<double>& values){report<<",\""<<name<<"\":[";for(size_t i=0;i<values.size();++i){if(i)report<<',';report<<values[i];}report<<']';};
 appendDoubles("latencySamplesMs",latency);appendDoubles("queueWaitSamplesMs",waits);appendDoubles("gpuSamplesMs",gpuSamples);
 report<<",\"batchSizes\":[";for(size_t i=0;i<batchSizes.size();++i){if(i)report<<',';report<<batchSizes[i];}report<<"]}";
 emit(report.str());return failed?2:0;
 }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}}
