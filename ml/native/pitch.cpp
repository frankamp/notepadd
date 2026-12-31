// The pitch part of one step (Notes.stack in model.py) in C++, timed and checked against PyTorch.
// Skips the zero start of each window, which is nearly half of the tables.
//   uv run python native/reference.py /tmp                  writes /tmp/win.f32 and /tmp/feat.f32
//   aarch64-linux-android30-clang++ -O3 -ffast-math -march=armv8.2-a+fp16 -static-libstdc++ native/pitch.cpp -o pitch
//   adb push pitch /tmp/win.f32 /tmp/feat.f32 /data/local/tmp/   then on the phone: ./pitch win.f32 feat.f32
#include <arm_neon.h>
#include <math.h>
#include <stdio.h>
#include <algorithm>
#include <chrono>
#include <vector>
const int PER=3,TOP=97,B=PER*TOP,KEYS=88,H[]={-12,0,12,19,24,28,31,34,36,40,43,48,55,60,64};
struct Row{int n;std::vector<float>c,s;};
static std::vector<Row> bank(int longest){std::vector<Row> r(B);for(int b=0;b<B;b++){double f=27.5*pow(2,(b-1)/(12.*PER));int n=(int)std::min<double>(longest,std::max(512.,34*16000/f));
  std::vector<double> w(n);double sum=0;for(int t=0;t<n;t++){double u=(t+.5)/n,a=u<.8?sin(M_PI/2*u/.8):cos(M_PI/2*(u-.8)/(1-.8));sum+=w[t]=a*a;}
  r[b].n=n;for(int t=0;t<n;t++){double p=2*M_PI*f/16000*t,v=w[t]/sum*2;r[b].c.push_back(v*cos(p));r[b].s.push_back(v*sin(p));}}return r;}
static void dot(const float*x,const Row&r,float&re,float&im){float32x4_t a[4]={},b[4]={};int i=0;for(;i+16<=r.n;i+=16)for(int j=0;j<4;j++){auto v=vld1q_f32(x+i+4*j);a[j]=vfmaq_f32(a[j],v,vld1q_f32(&r.c[i+4*j]));b[j]=vfmaq_f32(b[j],v,vld1q_f32(&r.s[i+4*j]));}
  re=vaddvq_f32(vaddq_f32(vaddq_f32(a[0],a[1]),vaddq_f32(a[2],a[3])));im=vaddvq_f32(vaddq_f32(vaddq_f32(b[0],b[1]),vaddq_f32(b[2],b[3])));for(;i<r.n;i++){re+=x[i]*r.c[i];im+=x[i]*r.s[i];}}
int main(int c,char**v){auto L=bank(4096),Q=bank(512);std::vector<float> x(4096),want(90*88),got(90*88);FILE*f=fopen(v[1],"rb");fread(x.data(),4,4096,f);fclose(f);f=fopen(v[2],"rb");fread(want.data(),4,want.size(),f);fclose(f);
  std::vector<double> ms;for(int k=0;k<2000;k++){auto t=std::chrono::steady_clock::now();float p[2][B];
    for(int q=0;q<2;q++)for(int b=0;b<B;b++){auto&r=(q?Q:L)[b];float re,im;dot(x.data()+4096-r.n,r,re,im);p[q][b]=log10f(re*re+im*im+1e-10f)/2;}
    int o=0;for(int h:H)for(int q=0;q<2;q++)for(int e=0;e<PER;e++,o++)for(int y=0;y<KEYS;y++){int b=(h+y)*PER+e;got[o*KEYS+y]=b>=0&&b<B?p[q][b]:-5;}
    ms.push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count());}
  float d=0;for(size_t i=0;i<got.size();i++)d=std::max(d,fabsf(got[i]-want[i]));std::sort(ms.begin(),ms.end());printf("pitch part: median %.3f ms, 99%% %.3f, worst %.3f; largest difference from PyTorch %.1e\n",ms[1000],ms[1980],ms.back(),d);}
