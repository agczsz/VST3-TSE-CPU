// Embedded Win32 VST3 editor. Only the controller and host handler are touched.
typedef struct Steinberg_ViewRect ViewRect;
typedef struct {
    Steinberg_IPlugView base;
    LONG refs;
    void *ctrl;
    HWND hwnd;
    WNDPROC original;
    Steinberg_IPlugFrame *frame;
    Handler *gesture;
    int width,height,drag;
    double shown[PARAMS];
} Editor;
enum { UI_W=440, UI_H=238, X0=24, X1=416 };
static U32 ui_add(void *p){return InterlockedIncrement(&((Editor*)p)->refs);}
static Result ui_query(void *p,const char *id,void **out){
    if(!out || !id)return BAD;
    *out=NULL;
    if(!SAME(id,Steinberg_FUnknown) && !SAME(id,Steinberg_IPlugView))return Steinberg_kNoInterface;
    *out=p;ui_add(p);return OK;
}
static void ui_begin(Editor *e,int id){
    e->drag=id;
    Handler *h=owner(e->ctrl)->handler;
    if(h){h->lpVtbl->addRef(h);e->gesture=h;h->lpVtbl->beginEdit(h,id);}
}
static void ui_end(Editor *e){
    Handler *h=e->gesture;int id=e->drag;
    e->gesture=NULL;e->drag=-1;
    if(h){h->lpVtbl->endEdit(h,id);h->lpVtbl->release(h);}
}
static void ui_set(Editor *e,double value){
    int id=e->drag;
    if(id<0)return;
    value=clamp(value);set_param(e->ctrl,id,value);
    Handler *h=e->gesture;
    if(h)h->lpVtbl->performEdit(h,id,value);
    if(e->hwnd)InvalidateRect(e->hwnd,NULL,FALSE);
}
static void box(HDC dc,int x,int y,int w,int h,int radius,COLORREF color){
    SetDCBrushColor(dc,color);
    RoundRect(dc,x,y,x+w,y+h,radius,radius);
}
static void label(HDC dc,int x,int y,int w,int size,int weight,COLORREF color,UINT align,const wchar_t *s){
    HFONT font=CreateFontW(-size,0,0,0,weight,FALSE,FALSE,FALSE,DEFAULT_CHARSET,OUT_DEFAULT_PRECIS,
        CLIP_DEFAULT_PRECIS,CLEARTYPE_QUALITY,DEFAULT_PITCH,L"Microsoft YaHei UI");
    HGDIOBJ old=SelectObject(dc,font);SetTextColor(dc,color);
    RECT r={x,y,x+w,y+size+10};DrawTextW(dc,s,-1,&r,DT_VCENTER|DT_SINGLELINE|align|DT_NOPREFIX);
    SelectObject(dc,old);DeleteObject(font);
}
static void ui_paint(Editor *e,HDC dest){
    RECT r; GetClientRect(e->hwnd,&r);
    if(!r.right || !r.bottom)return;
    HDC dc=CreateCompatibleDC(dest);HBITMAP bm=CreateCompatibleBitmap(dest,r.right,r.bottom);
    HGDIOBJ old=SelectObject(dc,bm);
    SetMapMode(dc,MM_ANISOTROPIC);SetWindowExtEx(dc,UI_W,UI_H,NULL);SetViewportExtEx(dc,r.right,r.bottom,NULL);
    SetBkMode(dc,TRANSPARENT);SelectObject(dc,GetStockObject(NULL_PEN));SelectObject(dc,GetStockObject(DC_BRUSH));
    COLORREF fg=RGB(241,247,251),muted=RGB(172,190,207),mint=RGB(76,224,187),amber=RGB(255,193,106);
    for(int i=0;i<PARAMS;i++)e->shown[i]=get_param(e->ctrl,i);
    int off=e->shown[BYPASS]>=.5;
    box(dc,-1,-1,UI_W+3,UI_H+3,0,RGB(19,27,38));
    label(dc,X0,10,300,20,650,fg,0,MODEL_DELAY>1000?L"Stream TSE  /  Burst":L"Stream TSE  /  Channel");
    label(dc,304,14,112,13,600,mint,DT_RIGHT,L"CPU  ·  FP32");
    box(dc,X0,51,X1-X0,1,0,RGB(54,69,85));
    for(int i=0;i<2;i++){
        int y=63+i*60;double v=e->shown[i];int thumb=X0+(int)round((X1-X0)*v);
        wchar_t val[40];swprintf(val,40,i?L"%+.1f dB":L"%.1f %%",plain(e->ctrl,i,v));
        label(dc,X0,y,240,15,500,fg,0,i?L"输出增益  Output":L"处理比例  Wet");
        label(dc,280,y,136,15,600,off?muted:mint,DT_RIGHT,val);
        box(dc,X0,y+34,X1-X0,6,6,RGB(60,78,96));
        if(thumb>X0)box(dc,X0,y+34,thumb-X0,6,6,off?muted:mint);
        box(dc,thumb-7,y+30,14,14,14,fg);
    }
    label(dc,X0,196,236,14,500,off?amber:muted,0,off?L"已旁路 · 输出原声":L"双击滑条恢复默认值");
    label(dc,258,196,102,14,500,fg,DT_RIGHT,L"旁路 Bypass");
    box(dc,374,198,42,22,22,off?amber:RGB(78,98,118));box(dc,off?397:377,201,16,16,16,fg);
    SetMapMode(dc,MM_TEXT);BitBlt(dest,0,0,r.right,r.bottom,dc,0,0,SRCCOPY);
    SelectObject(dc,old);DeleteObject(bm);DeleteDC(dc);
}
static LRESULT CALLBACK ui_proc(HWND w,UINT msg,WPARAM wp,LPARAM lp){
    Editor *e=(Editor*)GetWindowLongPtrW(w,GWLP_USERDATA);
    if(!e)return DefWindowProcW(w,msg,wp,lp);
    WNDPROC original=e->original;
    switch(msg){
    case WM_ERASEBKGND:return 1;
    case WM_PAINT:{PAINTSTRUCT ps;HDC dc=BeginPaint(w,&ps);ui_paint(e,dc);EndPaint(w,&ps);return 0;}
    case WM_PRINTCLIENT:ui_paint(e,(HDC)wp);return 0;
    case WM_TIMER:
        for(int i=0;i<PARAMS;i++)if(e->shown[i]!=get_param(e->ctrl,i)){InvalidateRect(w,NULL,FALSE);break;}
        return 0;
    case WM_LBUTTONDOWN:case WM_LBUTTONDBLCLK:case WM_MOUSEMOVE:{
        if(msg==WM_MOUSEMOVE && e->drag<0)return 0;
        RECT r;GetClientRect(w,&r);if(!r.right || !r.bottom)return 0;
        int x=MulDiv((short)LOWORD(lp),UI_W,r.right),y=MulDiv((short)HIWORD(lp),UI_H,r.bottom);
        if(msg!=WM_MOUSEMOVE){
            if(e->drag>=0)ui_end(e);
            if(y>=187 && y<=231 && x>=258){
                ui_begin(e,BYPASS);ui_set(e,1-get_param(e->ctrl,BYPASS));ui_end(e);return 0;
            }
            int id=abs(y-100)<=18?WET:abs(y-160)<=18?GAIN:-1;
            if(id<0)return 0;
            ui_begin(e,id);
            if(msg==WM_LBUTTONDBLCLK){ui_set(e,defaults[id]);ui_end(e);return 0;}
            SetCapture(w);
        }
        ui_set(e,(x-X0)/(double)(X1-X0));return 0;
    }
    case WM_CAPTURECHANGED:case WM_CANCELMODE:case WM_LBUTTONUP:
        if(e->drag>=0)ui_end(e);
        if(msg!=WM_CAPTURECHANGED && GetCapture()==w)ReleaseCapture();return 0;
    case WM_NCDESTROY:
        KillTimer(w,1);e->hwnd=NULL;SetWindowLongPtrW(w,GWLP_USERDATA,0);ui_end(e);break;
    }
    return CallWindowProcW(original,w,msg,wp,lp);
}
static Result ui_platform(void *p,const char *type){return type && !strcmp(type,"HWND")?OK:NO;}
static Result ui_size(void *p,ViewRect *r){
    Editor *e=p;if(!r)return BAD;*r=(ViewRect){0,0,e->width,e->height};return OK;
}
static Result ui_resize(void *p,ViewRect *r){
    Editor *e=p;if(!r || r->right<=r->left || r->bottom<=r->top)return BAD;
    e->width=r->right-r->left;e->height=r->bottom-r->top;
    if(e->hwnd)MoveWindow(e->hwnd,0,0,e->width,e->height,TRUE);return OK;
}
static Result ui_attach(void *p,void *parent,const char *type){
    Editor *e=p;
    if(e->hwnd || !IsWindow(parent) || ui_platform(p,type)!=OK)return NO;
    HWND w=CreateWindowExW(0,L"STATIC",L"Stream TSE",WS_CHILD|WS_CLIPSIBLINGS|SS_NOTIFY,
        0,0,e->width,e->height,parent,NULL,GetModuleHandleW(NULL),NULL);
    if(!w)return NO;
    e->hwnd=w;SetWindowLongPtrW(w,GWLP_USERDATA,(LONG_PTR)e);
    e->original=(WNDPROC)SetWindowLongPtrW(w,GWLP_WNDPROC,(LONG_PTR)ui_proc);
    if(!e->original){DestroyWindow(w);e->hwnd=NULL;return NO;}
    ViewRect r;ui_size(p,&r);
    if(e->frame)e->frame->lpVtbl->resizeView(e->frame,&e->base,&r);
    SetTimer(w,1,80,NULL);ShowWindow(w,SW_SHOWNA);InvalidateRect(w,NULL,FALSE);return OK;
}
static Result ui_remove(void *p){Editor *e=p;if(e->hwnd)DestroyWindow(e->hwnd);return OK;}
static Result ui_frame(void *p,Steinberg_IPlugFrame *frame){
    Editor *e=p;if(frame)frame->lpVtbl->addRef(frame);
    Steinberg_IPlugFrame *old=e->frame;e->frame=frame;if(old)old->lpVtbl->release(old);return OK;
}
static U32 ui_drop(void *p){
    Editor *e=p;U32 n=InterlockedDecrement(&e->refs);
    if(!n){ui_remove(e);ui_frame(e,NULL);drop(e->ctrl);free(e);}return n;
}
static Result ui_wheel(void *p,float distance){return NO;}
static Result ui_key(void *p,Steinberg_char16 key,int16_t code,int16_t mods){return NO;}
static Result ui_focus(void *p,Flag f){return OK;}
static Result ui_fixed(void *p){return NO;}
static Steinberg_IPlugViewVtbl editor_vt={ui_query,ui_add,ui_drop,ui_platform,ui_attach,ui_remove,
    ui_wheel,ui_key,ui_key,ui_size,ui_resize,ui_focus,ui_frame,ui_fixed,ui_size};
static Steinberg_IPlugView *view(void *self,const char *name){
    if(!name || strcmp(name,"editor"))return NULL;
    Editor *e=calloc(1,sizeof *e);if(!e)return NULL;
    e->base.lpVtbl=&editor_vt;e->refs=1;e->ctrl=self;retain(self);
    e->drag=-1;e->width=UI_W;e->height=UI_H;return &e->base;
}
