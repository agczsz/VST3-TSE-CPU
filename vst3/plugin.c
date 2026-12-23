// Win64 VST3 effect. No bridge, GUI toolkit or device access.
#include "engine.h"

typedef V(TChar) Char;
typedef V(IComponentHandler) Handler;
typedef struct V(AudioBusBuffers) Bus;
typedef struct V(ProcessData) Block;
typedef struct Instance Instance;
typedef struct { void *vtable; Instance *owner; } Interface;
enum { WET, GAIN, BYPASS, PARAMS };
static const double defaults[PARAMS]={1,.8,0}; // Output range -24 .. +6 dB
static const char *titles[PARAMS]={"Wet","Output","Bypass"};
static const char *units[PARAMS]={"%","dB",""};
struct Instance {
    Interface base, audio;
    LONG refs;
    int controller, initialized, active;
    Layout layout;
    Handler *handler;
    volatile LONG64 params[PARAMS];
    DSP *d;
};
static Instance *owner(void *p){ return ((Interface*)p)->owner; }
static void text(Char *dest,const char *src) {
    int i=0; while(i<127 && src[i]) {dest[i]=src[i]; i++;} dest[i]=0;
}
static double clamp(double x){ return fmin(1,fmax(0,x)); }
static double get_param(void *self,U32 id) {
    if(id>=PARAMS) return 0;
    LONG64 bits=InterlockedCompareExchange64(&owner(self)->params[id],0,0);
    double v; memcpy(&v,&bits,sizeof v); return v;
}
static Result set_param(void *self,U32 id,double v) {
    if(id>=PARAMS || !isfinite(v)) return BAD;
    v=id==BYPASS ? (v>=.5) : clamp(v);
    LONG64 bits; memcpy(&bits,&v,sizeof v);
    InterlockedExchange64(&owner(self)->params[id],bits); return OK;
}
static Result handler(void *self,Handler *h) {
    Instance *o=owner(self);
    if(h) h->lpVtbl->addRef(h);
    if(o->handler) o->handler->lpVtbl->release(o->handler);
    o->handler=h; return OK;
}
static Result initialize(void *self,Steinberg_FUnknown *ctx) {
    Instance *o=owner(self); if(o->initialized) return NO;
    o->initialized=1; return OK;
}
static Result terminate(void *self) {
    Instance *o=owner(self);
    if(o->d) { stop_worker(o->d); engine_free(&o->d->engine); free(o->d); o->d=NULL; }
    handler(self,NULL); o->initialized=o->active=0; return OK;
}
static U32 retain(void *self){return InterlockedIncrement(&owner(self)->refs);}
static U32 drop(void *self){
    Instance *o=owner(self); U32 refs=InterlockedDecrement(&o->refs);
    if(!refs){terminate(self); free(o);} return refs;
}
static Result query(void *self,const char *id,void **out) {
    if(!out) return BAD; *out=NULL; if(!id) return BAD;
    Instance *o=owner(self);
    if(SAME(id,Steinberg_FUnknown)||SAME(id,Steinberg_IPluginBase)||
       (o->controller?SAME(id,Steinberg_Vst_IEditController):SAME(id,Steinberg_Vst_IComponent))) *out=&o->base;
    else if(!o->controller && SAME(id,Steinberg_Vst_IAudioProcessor)) *out=&o->audio;
    else return Steinberg_kNoInterface;
    retain(self); return OK;
}

// Persist controls only. A saved project never includes voice buffers.
typedef struct { U32 magic,version; double values[PARAMS]; } Preset;
static Result save(void *self,Stream *s) {
    if(!s) return BAD;
    Preset p={0x45535453,1}; int n=0;
    for(int i=0;i<PARAMS;i++) p.values[i]=get_param(self,i);
    return s->lpVtbl->write(s,&p,sizeof p,&n)==OK && n==sizeof p ? OK : NO;
}
static Result restore(void *self,Stream *s) {
    if(!s) return BAD;
    Preset p; int n=0;
    if(s->lpVtbl->read(s,&p,sizeof p,&n)!=OK || n!=sizeof p || p.magic!=0x45535453 || p.version!=1) return NO;
    for(int i=0;i<PARAMS;i++) if(!isfinite(p.values[i])) return NO;
    for(int i=0;i<PARAMS;i++) set_param(self,i,p.values[i]);
    return OK;
}
static int count_params(void *self){return PARAMS;}
static Result info(void *self,int i,struct V(ParameterInfo) *p) {
    if(!p || (U32)i>=PARAMS) return BAD;
    memset(p,0,sizeof *p); p->id=i; p->defaultNormalizedValue=defaults[i];
    text(p->title,titles[i]); text(p->shortTitle,titles[i]); text(p->units,units[i]);
    p->flags=V(ParameterInfo_ParameterFlags_kCanAutomate);
    if(i==BYPASS){ p->stepCount=1; p->flags|=V(ParameterInfo_ParameterFlags_kIsBypass); }
    return OK;
}
static double plain(void *self,U32 id,double v) {
    v=clamp(v); return id==GAIN ? v*30-24 : id==WET ? v*100 : (v>=.5);
}
static double normalized(void *self,U32 id,double v) {
    return clamp(id==GAIN ? (v+24)/30 : id==WET ? v/100 : (v>=.5));
}
static Result format(void *self,U32 id,double v,Char *str) {
    if(!str || id>=PARAMS) return BAD;
    char buf[48]; snprintf(buf,sizeof buf,"%.2f",plain(self,id,v));
    text(str,id==BYPASS ? (v>=.5?"On":"Off") : buf); return OK;
}
static Result parse(void *self,U32 id,Char *str,double *v) {
    if(!str || !v || id>=PARAMS) return BAD;
    char buf[128]={0}, *end; for(int i=0;i<127 && str[i];i++) buf[i]=(char)str[i];
    if(id==BYPASS && (!_stricmp(buf,"On") || !_stricmp(buf,"Off"))) { *v=!_stricmp(buf,"On"); return OK; }
    double value=strtod(buf,&end); if(end==buf || !isfinite(value)) return NO;
    *v=normalized(self,id,value); return OK;
}
#include "editor.h"
static V(IEditControllerVtbl) controller_vt={query,retain,drop,initialize,terminate,restore,restore,save,
    count_params,info,format,parse,plain,normalized,get_param,set_param,handler,view};

static Result controller_id(void *self,char *id){ if(!id) return BAD; memcpy(id,control_id,16); return OK; }
static Result io_mode(void *self,int mode){return OK;}
static int buses(void *self,int type,int dir){return type==0 && (U32)dir<=1;}
static Result bus_info(void *self,int type,int dir,int index,struct V(BusInfo) *b) {
    if(!b || index || !buses(self,type,dir)) return BAD;
    memset(b,0,sizeof *b); b->direction=dir; b->flags=1;
    b->channelCount=owner(self)->layout==3 ? 2:1; text(b->name,dir?"Voice":"Mic"); return OK;
}
static Result routing(void *self,struct V(RoutingInfo) *in,struct V(RoutingInfo) *out) {
    if(!in || !out || in->mediaType || in->busIndex) return NO;
    *out=*in; return OK;
}
static Result enable_bus(void *self,int type,int dir,int index,Flag state) {
    return index==0 && buses(self,type,dir) ? OK:BAD;
}
static Result set_layout(void *self,Layout *in,int ni,Layout *out,int no) {
    if(!in || !out || ni!=1 || no!=1 || *in!=*out || (*in!=3 && *in!=V(SpeakerArr_kMono))) return NO;
    owner(self)->layout=*in; return OK;
}
static Result layout(void *self,int dir,int index,Layout *out) {
    if(!out || index || (U32)dir>1) return BAD; *out=owner(self)->layout; return OK;
}
static Result supports(void *self,int size){return (U32)size<=1 ? OK:NO;}
static U32 latency(void *self){ DSP *d=owner(self)->d; return d?d->latency:0; }
static U32 tail(void *self){return 0;}
static Result setup(void *self,struct V(ProcessSetup) *s) {
    Instance *o=owner(self);
    if(!s || o->active || !(s->sampleRate>=16000 && s->sampleRate<=192000) ||
       s->maxSamplesPerBlock<1 || s->maxSamplesPerBlock>8192 ||
       s->sampleRate!=floor(s->sampleRate) || supports(self,s->symbolicSampleSize)!=OK) return NO;
    if(!o->d) o->d=calloc(1,sizeof(DSP));
    DSP *d=o->d; if(!d) return NO;
    d->offline=s->processMode!=V(ProcessModes_kRealtime);
    d->hold=(int)fmax(round(s->sampleRate*(MODEL_DELAY>1000?.050:.046)),s->maxSamplesPerBlock+ceil(s->sampleRate*.030));
    d->latency=d->hold+(int)round(s->sampleRate*(MODEL_DELAY/(double)MODEL_RATE+.001));
    if(d->rate!=(int)s->sampleRate) {
        d->rate=(int)s->sampleRate;
        design(&d->down,d->rate); design(&d->up,MODEL_RATE);
    }
    return OK;
}
static void targets(void *self,float *wet,float *vol) {
    int bypass=get_param(self,BYPASS)>=.5;
    *wet=bypass ? 0 : (float)get_param(self,WET);
    *vol=bypass ? 1 : (float)pow(10,plain(self,GAIN,get_param(self,GAIN))/20);
}
static Result processing(void *self,Flag on) {
    Instance *o=owner(self);
    if(on) {
        if(!o->active) return NO;
        float wet,vol; targets(self,&wet,&vol); reset_dsp(o->d,wet,vol);
    }
    return OK;
}
static Result active(void *self,Flag on) {
    Instance *o=owner(self); if(o->active==!!on) return OK;
    if(!on){stop_worker(o->d); o->active=0; return OK;}
    if(!o->d || !start_worker(o->d)) return NO;
    o->active=1; return processing(self,1);
}
static V(IComponentVtbl) component_vt={query,retain,drop,initialize,terminate,controller_id,io_mode,
    buses,bus_info,routing,enable_bus,active,restore,save};

#define BUF32 Steinberg_Vst_AudioBusBuffers_channelBuffers32
#define BUF64 Steinberg_Vst_AudioBusBuffers_channelBuffers64
static float read_channel(Bus *b,int wide,int c,int i) {
    if(!b || c>=b->numChannels || (b->silenceFlags & (1ULL<<c))) return 0;
    float x=0;
    if(wide){if(b->BUF64 && b->BUF64[c]) x=(float)b->BUF64[c][i];}
    else if(b->BUF32 && b->BUF32[c]) x=b->BUF32[c][i];
    return isfinite(x)?x:0;
}
static void automate(void *self,V(IParameterChanges) *changes) {
    if(!changes) return;
    int n=changes->lpVtbl->getParameterCount(changes);
    for(int i=0;i<n;i++) {
        V(IParamValueQueue) *q=changes->lpVtbl->getParameterData(changes,i);
        if(!q) continue;
        int count=q->lpVtbl->getPointCount(q),offset; double v;
        if(count>0 && q->lpVtbl->getPoint(q,count-1,&offset,&v)==OK)
            set_param(self,q->lpVtbl->getParameterId(q),v);
    }
}
static Result process(void *self,Block *b) {
    if(!b) return BAD;
    automate(self,b->inputParameterChanges);
    if(!b->numSamples || !b->numOutputs || !b->outputs) return OK;
    int wide=b->symbolicSampleSize;
    Bus *in=b->numInputs?b->inputs:NULL, *out=b->outputs;
    if(supports(self,wide)!=OK || out->numChannels<1 || out->numChannels>2) return BAD;
    DSP *d=owner(self)->d; int live=d && owner(self)->active;
    float wet,vol; targets(self,&wet,&vol);
    float slew=live?1.f/(.003f*d->rate):0;
    U64 silent=(1u<<out->numChannels)-1;
    for(int i=0;i<b->numSamples;i++) {
        float y[2]={0};
        if(live) {
            float l=read_channel(in,wide,0,i),r=in && in->numChannels>1?read_channel(in,wide,1,i):l;
            unsigned w=d->pos%DRY_SIZE, a=(d->pos-d->latency)%DRY_SIZE;
            d->dry[0][w]=l; d->dry[1][w]=r;
            float voice=tick(d,.5f*(l+r));
            if(!d->pos){ d->mix=wet; d->vol=vol; }
            d->mix+=slew*(wet-d->mix); d->vol+=slew*(vol-d->vol);
            if(fabsf(wet-d->mix)<1e-5f) d->mix=wet;
            if(fabsf(vol-d->vol)<1e-5f) d->vol=vol;
            for(int c=0;c<out->numChannels;c++) y[c]=d->vol*(voice*d->mix+d->dry[c][a]*(1-d->mix));
            d->pos++;
        }
        for(int c=0;c<out->numChannels;c++) {
            if(y[c]!=0) silent&=~(1ULL<<c);
            if(wide){if(out->BUF64 && out->BUF64[c]) out->BUF64[c][i]=y[c];}
            else if(out->BUF32 && out->BUF32[c]) out->BUF32[c][i]=y[c];
        }
    }
    out->silenceFlags=silent; return live?OK:NO;
}
static V(IAudioProcessorVtbl) processor_vt={query,retain,drop,set_layout,layout,supports,latency,setup,processing,process,tail};

// Static factory: keep a module-owned reference for the lifetime of the DLL.
static LONG factory_refs=1;
static U32 f_add(void *self){return InterlockedIncrement(&factory_refs);}
static U32 f_drop(void *self){return InterlockedDecrement(&factory_refs);}
static Result f_query(void *self,const char *id,void **out) {
    if(!out) return BAD; *out=NULL;
    if(!id || !(SAME(id,Steinberg_FUnknown)||SAME(id,Steinberg_IPluginFactory)||SAME(id,Steinberg_IPluginFactory2)))
        return Steinberg_kNoInterface;
    *out=self; f_add(self); return OK;
}
static Result factory_info(void *self,struct Steinberg_PFactoryInfo *p) {
    if(!p) return BAD; memset(p,0,sizeof *p); strcpy(p->vendor,"Stream TSE"); return OK;
}
static int classes(void *self){return 2;}
static Result class_info2(void *self,int i,struct Steinberg_PClassInfo2 *p) {
    if(!p || (U32)i>1) return BAD;
    memset(p,0,sizeof *p); memcpy(p->cid,i?control_id:class_id,16); p->cardinality=INT32_MAX;
    strcpy(p->category,i?"Component Controller Class":"Audio Module Class");
    strcpy(p->name,i?NAME " Controller":NAME); strcpy(p->vendor,"Stream TSE");
    if(!i) strcpy(p->subCategories,"Fx|Restoration");
    strcpy(p->version,"1.0.1"); strcpy(p->sdkVersion,"VST 3.8.1"); return OK;
}
static Result class_info(void *self,int i,struct Steinberg_PClassInfo *p) {
    struct Steinberg_PClassInfo2 ext;
    if(!p || class_info2(self,i,&ext)!=OK) return BAD; memcpy(p,&ext,sizeof *p); return OK;
}
static Result create(void *self,const char *cid,const char *iid,void **out) {
    if(!out) return BAD; *out=NULL; if(!cid || !iid) return BAD;
    int ctrl=!memcmp(cid,control_id,16);
    if(!ctrl && memcmp(cid,class_id,16)) return Steinberg_kNoInterface;
    Instance *o=calloc(1,sizeof *o); if(!o) return NO;
    o->refs=1; o->controller=ctrl; o->layout=3;
    o->base=(Interface){ctrl?(void*)&controller_vt:(void*)&component_vt,o};
    o->audio=(Interface){&processor_vt,o};
    for(int i=0;i<PARAMS;i++) set_param(&o->base,i,defaults[i]);
    Result result=query(&o->base,iid,out); drop(&o->base); return result;
}
static Steinberg_IPluginFactory2Vtbl factory_vt={f_query,f_add,f_drop,factory_info,classes,class_info,create,class_info2};
static Steinberg_IPluginFactory2 factory={&factory_vt};
EXPORT Steinberg_IPluginFactory2 *GetPluginFactory(void){f_add(&factory); return &factory;}
EXPORT Flag InitDll(void){return 1;}
EXPORT Flag ExitDll(void){return 1;}

#ifdef STREAM_TSE_TEST
// Local test build only; never needed by a host or by the release DLL.
EXPORT int TSE_TestEngine(const float *in,float *out,int blocks) {
    Engine *e=calloc(1,sizeof *e); if(!e) return 0;
    int ok=engine_open(e);
    for(int i=0;ok && i<blocks;i++) ok=engine_step(e,in+GROUP_SIZE*i,out+GROUP_SIZE*i);
    engine_free(e);free(e);return ok;
}
EXPORT void TSE_TestStats(void *component, U64 *stats) {
    DSP *d=owner(component)->d;
    stats[0]=d?d->pos:0; stats[1]=d?d->misses:0;
    stats[2]=d?d->writer:0; stats[3]=d?d->reader:0;
    stats[4]=d?d->steps:0;stats[5]=d?d->step_ticks:0;stats[6]=d?d->step_max:0;
    LARGE_INTEGER freq;QueryPerformanceFrequency(&freq);stats[7]=freq.QuadPart;
    for(int i=0;i<32;i++)stats[8+i]=d?d->step_hist[i]:0;
    stats[106]=d?d->selected_cores:0;stats[107]=d?d->core_mask:0;
    stats[40]=d?d->queue_max:0;stats[41]=d?d->resets:0;
    for(int i=0;i<64;i++)stats[42+i]=d?d->age_hist[i]:0;
}
#endif
