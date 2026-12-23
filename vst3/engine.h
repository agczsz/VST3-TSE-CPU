// Stream TSE / Windows x64. The host owns all audio I/O.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <mmsystem.h>
#include <avrt.h>
#include <xmmintrin.h>
#include <stdint.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "vendor/vst3_c_api/vst3_c_api.h"
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wmacro-redefined"
#include "vendor/onnxruntime_c_api.h"
#pragma clang diagnostic pop
#include "model.h"

#define HOP 64
#define RING 256
#define FIR_MAX 196
#define PHASES 480
#define DRY_SIZE 65536
#define MODEL_RATE 16000
#define PI 3.14159265358979323846
#define OK 0
#define NO 1
#define BAD Steinberg_kInvalidArgument
#define V(n) Steinberg_Vst_##n
#define SAME(i, n) (memcmp((i), n##_iid, 16)==0)
#define EXPORT __declspec(dllexport)

typedef int32_t Result;
typedef uint32_t U32;
typedef uint64_t U64;
typedef uint8_t Flag;
typedef V(SpeakerArrangement) Layout;
typedef struct Steinberg_IBStream Stream;

// CPU sessions only. The fixed speaker is baked into the exported model: the
// emb input is multiplied by zero. No speaker recordings or external profiles.
static const Steinberg_TUID class_id = SMTG_INLINE_UID(0x80399122,0x41f2440b,0x813e3041,CLASS_SUFFIX);
static const Steinberg_TUID control_id = SMTG_INLINE_UID(0x09dd2ef1,0x13814501,0x9b7baae5,CLASS_SUFFIX);

typedef struct {
    HMODULE dll;
    const OrtApi *api;
    OrtEnv *env;
    OrtSession *session;
    OrtMemoryInfo *mem;
    OrtValue *input[2][NUM_INPUTS], *output[2][NUM_INPUTS-1];
    float data[2][STATE_SIZE], mix[GROUP_SIZE], emb[192], wave[GROUP_SIZE];
    int bank;
    double envPower, gain;
    float gains[MODEL_DELAY/HOP], gate;
    unsigned head;
} Engine;

static int resource(wchar_t *buf, const wchar_t *file) {
    HMODULE self = NULL;
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
        GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, (LPCWSTR)&class_id, &self)) return 0;
    DWORD n = GetModuleFileNameW(self,buf,1024);
    if (!n || n>=1024) return 0;
    wchar_t *end = wcsrchr(buf,L'\\');
    if (!end || n+wcslen(file)+20>=1024) return 0;
    wcscpy(end+1,L"Resources\\"); wcscat(buf,file);
    return 1;
}

static int checked(Engine *e,OrtStatus *s) {
    if (!s) return 1;
    OutputDebugStringA(e->api->GetErrorMessage(s));
    e->api->ReleaseStatus(s);
    return 0;
}

static void engine_free(Engine *e) {
    const OrtApi *a=e->api;
    if (a) {
        for (int b=0;b<2;b++) {
            for (int i=0;i<NUM_INPUTS;i++) if(e->input[b][i]) a->ReleaseValue(e->input[b][i]);
            if(e->output[b][0]) a->ReleaseValue(e->output[b][0]);
        }
        if(e->mem) a->ReleaseMemoryInfo(e->mem);
        if(e->session) a->ReleaseSession(e->session);
        if(e->env) a->ReleaseEnv(e->env);
    }
    if(e->dll) FreeLibrary(e->dll);
    memset(e,0,sizeof *e);
}

static void engine_reset(Engine *e) {
    e->bank=0; e->head=0; e->envPower=e->gain=e->gate=0;
    memset(e->data[0],0,sizeof e->data[0]);
    for(unsigned i=0;i<MODEL_DELAY/HOP;i++) e->gains[i]=1;
}

static int engine_step(Engine *e, const float *src, float *dst) {
    float undo[GROUP_SIZE/HOP];
    for(int off=0;off<GROUP_SIZE;off+=HOP) {
        double power=0;
        for(int i=0;i<HOP;i++) power+=src[off+i]*src[off+i];
        const double alpha=0.9950124791926823; // exp(-64 / (16000 * .8))
        e->envPower=alpha*e->envPower+(1-alpha)*power/HOP;
        double target=fmin(15.8489319246,0.1/fmax(.004,sqrt(e->envPower)));
        e->gain=e->gain>0 ? .7*e->gain+.3*target : target;
        undo[off/HOP]=e->gains[e->head]; e->gains[e->head]=(float)e->gain;
        e->head=(e->head+1)%(MODEL_DELAY/HOP);
        for(int i=0;i<HOP;i++) e->mix[off+i]=src[off+i]*(float)e->gain;
    }
    int b=e->bank;
    if(!checked(e,e->api->Run(e->session,NULL,input_names,(const OrtValue *const*)e->input[b],
        NUM_INPUTS,output_names,NUM_INPUTS-1,e->output[b]))) return 0;
    e->bank ^= 1;
    for(int off=0;off<GROUP_SIZE;off+=HOP) {
        double power=0;
        for(int i=0;i<HOP;i++) { dst[off+i]=e->wave[off+i]/undo[off/HOP]; power+=dst[off+i]*dst[off+i]; }
        if(!isfinite(power)) return 0;
        // Update per 4ms frame, preserving the desktop gate's 8ms time constant.
        e->gate=.806225775f*e->gate+.193774225f*(power>HOP*1e-10);
        for(int i=0;i<HOP;i++) dst[off+i]*=e->gate;
    }
    return 1;
}

static int engine_open(Engine *e) {
    if(e->session) return 1;
    wchar_t path[1024]; OrtSessionOptions *opts=NULL;
    if(!resource(path,L"StreamTSE_ort_1232.dll")) return 0;
    e->dll=LoadLibraryExW(path,NULL,LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR|LOAD_LIBRARY_SEARCH_SYSTEM32);
    if(!e->dll) return 0;
    const OrtApiBase* (WINAPI *getapi)(void)=(void*)GetProcAddress(e->dll,"OrtGetApiBase");
    if(!getapi || !(e->api=getapi()->GetApi(ORT_API_VERSION))) goto fail;
    const OrtApi *a=e->api;
    #define TRY(fn) if(!checked(e,a->fn)) goto fail
    TRY(CreateEnv(ORT_LOGGING_LEVEL_ERROR,"StreamTSE",&e->env));
    TRY(CreateSessionOptions(&opts));
    TRY(SetIntraOpNumThreads(opts,1)); TRY(SetInterOpNumThreads(opts,1));
    TRY(SetSessionGraphOptimizationLevel(opts,ORT_ENABLE_ALL));
    if(!resource(path,MODEL_FILE)) goto fail;
    TRY(CreateSession(e->env,path,opts,&e->session));
    a->ReleaseSessionOptions(opts); opts=NULL;
    TRY(CreateCpuMemoryInfo(OrtArenaAllocator,OrtMemTypeDefault,&e->mem));
    for(int b=0;b<2;b++) {
        int off=0;
        for(int i=0;i<NUM_INPUTS;i++) {
            float *buf=i==0?e->mix:i==1?e->emb:e->data[b]+off;
            TRY(CreateTensorWithDataAsOrtValue(e->mem,buf,element_count[i]*sizeof(float),
                shapes[i],ranks[i],ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,&e->input[b][i]));
            if(i>=2) { off+=element_count[i]; e->output[1-b][i-1]=e->input[b][i]; }
        }
        TRY(CreateTensorWithDataAsOrtValue(e->mem,e->wave,sizeof e->wave,shapes[0],2,
            ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,&e->output[b][0]));
    }
    #undef TRY
    engine_reset(e);
    float zero[GROUP_SIZE]={0},tmp[GROUP_SIZE];
    for(int i=0;i<8;i++) if(!engine_step(e,zero,tmp)) goto fail;
    engine_reset(e); return 1;
fail:
    if(opts) e->api->ReleaseSessionOptions(opts);
    engine_free(e); return 0;
}

// Causal windowed-sinc converters, 0.5 ms group delay in each direction.
// The host and model clocks are integer counters, including at 44.1 kHz.
typedef struct {
    float taps[PHASES][FIR_MAX], hist[FIR_MAX*2];
    int count,head;
} Fir;
static double i0(double x) {
    double sum=1, t=1;
    for(int i=1;i<24;i++){ t*=x*x/(4*i*i); sum+=t; }
    return sum;
}
static void design(Fir *f,int rate) {
    double half=rate*.0005, cutoff=14400./rate;
    f->count=(int)ceil(2*half)+1;
    for(int p=0;p<PHASES;p++) {
        double sum=0;
        for(int j=0;j<f->count;j++) {
            double x=j+p/(double)PHASES-half, u=x/half, z=PI*cutoff*x;
            double w=fabs(u)>1 ? 0 : i0(6*sqrt(fmax(0,1-u*u)))/i0(6);
            double v=w*(fabs(z)<1e-12?1:sin(z)/z);
            f->taps[p][j]=(float)v; sum+=v;
        }
        for(int j=0;j<f->count;j++) f->taps[p][j]/=(float)sum;
    }
}
static void push(Fir *f,float value) {
    if(--f->head<0) f->head=f->count-1;
    f->hist[f->head]=f->hist[f->head+f->count]=value;
}
static float sample(Fir *f,int phase) {
    float v=0; const float *x=f->hist+f->head, *h=f->taps[phase];
    for(int j=0;j<f->count;j++) v+=h[j]*x[j];
    return v;
}

// Slots have exactly one owner (0 free, 1 worker, 2 completed).
// Late frames are discarded, never replaced by unfiltered microphone data.
typedef struct { volatile LONG state; U64 seq; unsigned epoch; float in[GROUP_SIZE],out[GROUP_SIZE]; } Slot;
typedef struct {
    Engine engine;
    HANDLE event, thread;
    volatile LONG stop;
    Slot slots[RING];
    _Atomic unsigned writer;
    unsigned reader, epoch;
    int rate, hold, latency, offline;
    U64 pos, nextDown, nextUp;
    Fir down, up;
    float input[GROUP_SIZE], output[GROUP_SIZE], dry[2][DRY_SIZE];
    float mix, vol;
    unsigned misses;
    U64 steps, step_ticks, step_max;
    unsigned step_hist[32];
    int timer, selected_cores;
    U64 core_mask;
    U64 queue_max, age_hist[64], resets;
} DSP;

// EfficiencyClass is relative: a *higher* value denotes a faster core.
// CPU Sets constrain only our worker. Never change the host process affinity.
// Respect process CPU sets, hard affinity, reservations and processor groups.
static int pin_worker_to_performance_cores(HANDLE thread) {
    ULONG bytes=0;
    HANDLE process=GetCurrentProcess();
    GetSystemCpuSetInformation(NULL,0,&bytes,process,0);
    if(!bytes || bytes>4*1024*1024) return 0;
    BYTE *info=calloc(1,bytes); ULONG *ids=calloc(bytes/8,sizeof(ULONG));
    if(!info || !ids){free(info);free(ids);return 0;}
    ULONG allowedCount=0; GetProcessDefaultCpuSets(process,NULL,0,&allowedCount);
    ULONG *allowed=allowedCount?calloc(allowedCount,sizeof(ULONG)):NULL;
    if(allowedCount && (!allowed || !GetProcessDefaultCpuSets(process,allowed,allowedCount,&allowedCount))) {
        free(info);free(ids);free(allowed);return 0;
    }
    USHORT groups[64],groupCount=64; DWORD_PTR mask=0,systemMask=0;
    int grouped=GetProcessGroupAffinity(process,&groupCount,groups);
    int masked=grouped && groupCount==1 && GetProcessAffinityMask(process,&mask,&systemMask) && mask;
    int best=-1; ULONG count=0;
    if(GetSystemCpuSetInformation((PSYSTEM_CPU_SET_INFORMATION)info,bytes,&bytes,process,0)) {
        for(ULONG off=0;off+8<=bytes;) {
            SYSTEM_CPU_SET_INFORMATION *x=(void*)(info+off);
            if(!x->Size || x->Size>bytes-off)break;
            off+=x->Size;
            if(x->Type!=CpuSetInformation || x->Size<sizeof *x)continue;
            if(x->CpuSet.Allocated && !x->CpuSet.AllocatedToTargetProcess)continue;
            if(masked && (x->CpuSet.Group!=groups[0] || !(mask&(1ULL<<x->CpuSet.LogicalProcessorIndex))))continue;
            if(allowedCount) {
                int found=0;
                for(ULONG j=0;j<allowedCount;j++)if(allowed[j]==x->CpuSet.Id){found=1;break;}
                if(!found)continue;
            }
            if(x->CpuSet.EfficiencyClass>best){best=x->CpuSet.EfficiencyClass;count=0;}
            if(x->CpuSet.EfficiencyClass==best)ids[count++]=x->CpuSet.Id;
        }
    }
    // Allow Windows to choose among all fastest logical CPUs. This avoids
    // pinning to one busy P-core while excluding lower-efficiency E-cores.
    int ok=0;
    if(count && grouped && groupCount==1) {
        GROUP_AFFINITY affinity={0};affinity.Group=groups[0];
        for(ULONG off=0;off+8<=bytes;) {
            SYSTEM_CPU_SET_INFORMATION *x=(void*)(info+off);
            if(!x->Size || x->Size>bytes-off)break;
            off+=x->Size;
            if(x->Type==CpuSetInformation && x->CpuSet.Group==groups[0])
                for(ULONG j=0;j<count;j++)if(ids[j]==x->CpuSet.Id)affinity.Mask|=1ULL<<x->CpuSet.LogicalProcessorIndex;
        }
        if(affinity.Mask)ok=SetThreadGroupAffinity(thread,&affinity,NULL);
    }
    if(count && !ok)ok=SetThreadSelectedCpuSets(thread,ids,count);
    free(info);free(ids);free(allowed); return ok?(int)count:0;
}
static DWORD WINAPI worker(void *arg) {
    DSP *d=arg; unsigned n=0, epoch=0; U64 next=0;
    SetThreadPriority(GetCurrentThread(),THREAD_PRIORITY_HIGHEST);
    _mm_setcsr(_mm_getcsr()|0x8040u); // Flush subnormal recurrent activations to zero.
    THREAD_POWER_THROTTLING_STATE power={1,1,0};
    SetThreadInformation(GetCurrentThread(),ThreadPowerThrottling,&power,sizeof power);
    DWORD task=0; HANDLE mmcss=AvSetMmThreadCharacteristicsW(L"Pro Audio",&task);
    d->selected_cores=pin_worker_to_performance_cores(GetCurrentThread());
#ifdef STREAM_TSE_TEST
    LARGE_INTEGER freq;QueryPerformanceFrequency(&freq);
#endif
    while(!InterlockedCompareExchange(&d->stop,0,0)) {
        Slot *s=&d->slots[n%RING];
        if(InterlockedCompareExchange(&s->state,1,1)!=1) { WaitForSingleObject(d->event,INFINITE); continue; }
        if(s->epoch!=epoch || s->seq!=next) {engine_reset(&d->engine); d->resets++;}
        epoch=s->epoch; next=s->seq+1;
#ifdef STREAM_TSE_TEST
        LARGE_INTEGER t0,t1;QueryPerformanceCounter(&t0);
#endif
        if(!engine_step(&d->engine,s->in,s->out)) { memset(s->out,0,sizeof s->out); engine_reset(&d->engine); }
#ifdef STREAM_TSE_TEST
        QueryPerformanceCounter(&t1);
        PROCESSOR_NUMBER current;GetCurrentProcessorNumberEx(&current);
        if(current.Group==0 && current.Number<64)d->core_mask|=1ULL<<current.Number;
        U64 backlog=(d->writer-n); if(backlog>d->queue_max)d->queue_max=backlog;
        unsigned age=(unsigned)backlog;d->age_hist[age<63?age:63]++;
        U64 elapsed=t1.QuadPart-t0.QuadPart;d->steps++;d->step_ticks+=elapsed;
        if(elapsed>d->step_max)d->step_max=elapsed;
        unsigned bucket=(unsigned)(elapsed*1000/freq.QuadPart);d->step_hist[bucket<31?bucket:31]++;
#endif
        InterlockedExchange(&s->state,2); n++;
    }
    if(mmcss)AvRevertMmThreadCharacteristics(mmcss);
    return 0;
}
static void stop_worker(DSP *d) {
    if(d->thread) {
        InterlockedExchange(&d->stop,1); SetEvent(d->event);
        WaitForSingleObject(d->thread,INFINITE); CloseHandle(d->thread); d->thread=NULL;
    }
    if(d->event){CloseHandle(d->event);d->event=NULL;}
    if(d->timer){timeEndPeriod(1);d->timer=0;}
}
static int start_worker(DSP *d) {
    stop_worker(d);
    if(!engine_open(&d->engine)) return 0;
    memset(d->slots,0,sizeof d->slots);
    d->stop=0; d->writer=d->reader=0;
    if(d->offline) return 1;
    d->timer=timeBeginPeriod(1)==TIMERR_NOERROR;
    d->event=CreateEventW(NULL,FALSE,FALSE,NULL);
    if(!d->event) return 0;
    d->thread=CreateThread(NULL,0,worker,d,0,NULL);
    return d->thread!=NULL;
}
static void reset_dsp(DSP *d,float mix,float vol) {
    d->pos=d->nextDown=d->nextUp=0; d->epoch++; d->misses=0;
    d->mix=mix; d->vol=vol;
    memset(d->dry,0,sizeof d->dry);
    memset(d->down.hist,0,sizeof d->down.hist); memset(d->up.hist,0,sizeof d->up.hist);
    if(d->offline) {engine_reset(&d->engine); d->reader=d->writer=0; memset(d->slots,0,sizeof d->slots);}
}
static void submit(DSP *d,U64 seq) {
    Slot *s=&d->slots[d->writer%RING];
    if(InterlockedCompareExchange(&s->state,0,0)!=0) return;
    s->seq=seq; s->epoch=d->epoch; d->writer++;
    if(d->offline) {
        unsigned mxcsr=_mm_getcsr();_mm_setcsr(mxcsr|0x8040u);
        if(!engine_step(&d->engine,d->input,s->out)) memset(s->out,0,sizeof s->out);
        _mm_setcsr(mxcsr);
        InterlockedExchange(&s->state,2);
    } else {
        memcpy(s->in,d->input,sizeof d->input); InterlockedExchange(&s->state,1); SetEvent(d->event);
    }
}
static void receive(DSP *d,U64 seq) {
    for(int i=0;i<RING;i++) {
        Slot *s=&d->slots[d->reader%RING];
        if(InterlockedCompareExchange(&s->state,2,2)!=2) break;
        if(s->epoch!=d->epoch) { InterlockedExchange(&s->state,0); d->reader++; continue; }
        if(s->seq>seq) { d->misses++; memset(d->output,0,sizeof d->output); return; }
        int match=s->seq==seq;
        if(match) memcpy(d->output,s->out,sizeof s->out);
        InterlockedExchange(&s->state,0); d->reader++;
        if(match) return;
    }
    d->misses++; memset(d->output,0,sizeof d->output);
}
static float tick(DSP *d,float x) {
    push(&d->down,x);
    U64 t=d->nextDown*d->rate;
    if(t/MODEL_RATE==d->pos) {
        d->input[d->nextDown%GROUP_SIZE]=sample(&d->down,(int)(t%MODEL_RATE)*PHASES/MODEL_RATE);
        if(d->nextDown%GROUP_SIZE==GROUP_SIZE-1) submit(d,d->nextDown/GROUP_SIZE);
        d->nextDown++;
    }
    if(d->pos<(U64)d->hold) return 0;
    t=(d->pos-d->hold)*MODEL_RATE;
    if(t/d->rate==d->nextUp) {
        if(d->nextUp%GROUP_SIZE==0) receive(d,d->nextUp/GROUP_SIZE);
        push(&d->up,d->output[d->nextUp%GROUP_SIZE]); d->nextUp++;
    }
    return sample(&d->up,(int)(t%d->rate)*PHASES/d->rate);
}

