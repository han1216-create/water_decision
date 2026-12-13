from pathlib import Path
import os, secrets, sqlite3, json, time, threading, uuid, subprocess, shutil, base64, math
from collections import Counter
from datetime import datetime
from functools import wraps
from flask import Flask, request, session, jsonify, render_template, redirect, send_from_directory, abort, Response, stream_with_context
from werkzeug.security import generate_password_hash, check_password_hash
from PIL import Image, ImageDraw, ImageFont
import cv2, numpy as np, requests
from dotenv import load_dotenv
ROOT=Path(__file__).resolve().parent
load_dotenv(ROOT/'.env')
DATA=ROOT/'data'; DATA.mkdir(exist_ok=True)
MEDIA=DATA/'media'; MEDIA.mkdir(exist_ok=True)
WEIGHTS=ROOT/'models'/'best.pt'
secret=DATA/'secret.txt'
if not secret.exists(): secret.write_text(secrets.token_hex(32))
app=Flask(__name__); app.secret_key=secret.read_text().strip()
app.config.update(MAX_CONTENT_LENGTH=105*1024*1024,SESSION_COOKIE_HTTPONLY=True,SESSION_COOKIE_SAMESITE='Lax',SESSION_COOKIE_SECURE=os.getenv('SECURE_COOKIE','0')=='1')
NAMES=['塑料垃圾','自然漂浮物','其他杂物']; COLORS=['#16b3ff','#49d593','#ffad50']; Image.MAX_IMAGE_PIXELS=30_000_000
DEMO=ROOT/'static'/'demo'; LOCK=threading.Lock(); MODEL=None; JOBS={}; JOBLOCK=threading.Lock(); ACTIVE=threading.BoundedSemaphore(2); LIMITS={}; RATELOCK=threading.Lock()
def db():
    c=sqlite3.connect(DATA/'app.db',timeout=15); c.row_factory=sqlite3.Row; return c
with db() as c:
    c.executescript('CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY, username TEXT UNIQUE, password TEXT); CREATE TABLE IF NOT EXISTS records(id TEXT PRIMARY KEY, uid INTEGER, kind TEXT, name TEXT, created TEXT, counts TEXT, original TEXT, output TEXT, detail TEXT);')
with db() as c:
    c.execute('CREATE TABLE IF NOT EXISTS ai_usage(id TEXT PRIMARY KEY, uid INTEGER, day TEXT, state TEXT, prompt INTEGER, completion INTEGER, total INTEGER)')
AI_DAILY=20
AI_GLOBAL=100
def usage(uid):
    day=datetime.now().date().isoformat()
    with db() as c:
        a=c.execute('SELECT COUNT(*),COALESCE(SUM(total),0),SUM(CASE WHEN total IS NULL THEN 1 ELSE 0 END) FROM ai_usage WHERE uid=? AND day=?',(uid,day)).fetchone()
        b=c.execute('SELECT COUNT(*),COALESCE(SUM(total),0),SUM(CASE WHEN total IS NULL THEN 1 ELSE 0 END) FROM ai_usage WHERE uid=?',(uid,)).fetchone()
        g=c.execute('SELECT COUNT(*) FROM ai_usage WHERE day=?',(day,)).fetchone()[0]
    return dict(day=day,calls=a[0],limit=AI_DAILY,global_remaining=max(0,AI_GLOBAL-g),today_tokens=a[1],today_unknown=a[2] or 0,total_tokens=b[1],unknown=b[2] or 0)
def err(msg,code=400): return jsonify(error=msg),code
def auth(fn):
    @wraps(fn)
    def wrapped(*a,**k):
        if not session.get('uid'): return err('请先登录',401)
        return fn(*a,**k)
    return wrapped
@app.get('/api/ai-usage')
@auth
def ai_usage():return jsonify(usage(session['uid']))
def rate(key,seconds):
    with RATELOCK:
        now=time.monotonic(); old=LIMITS.get(key,-1e9)
        if now-old<seconds:return False
        LIMITS[key]=now;return True
@app.before_request
def csrf():
    if request.method=='POST' and request.headers.get('X-CSRF-Token')!=session.get('csrf','missing'): return err('会话校验失败，请刷新页面',403)
@app.errorhandler(413)
def too_big(e):return err('文件超过100MB限制',413)
@app.after_request
def headers(r):
    r.headers['X-Content-Type-Options']='nosniff';r.headers['X-Frame-Options']='DENY';r.headers['Referrer-Policy']='no-referrer';r.headers['Permissions-Policy']='camera=(self), microphone=()';r.headers['Content-Security-Policy']="default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; media-src 'self' blob:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
    if request.path.startswith(('/api/','/media/')):r.headers['Cache-Control']='no-store'
    return r
@app.get('/')
def home():
    session.setdefault('csrf',secrets.token_hex(24)); return render_template('index.html',csrf=session['csrf'],user=session.get('username',''),demos=sorted(p.name for p in DEMO.iterdir()))
@app.post('/api/auth/<action>')
def login(action):
    if action=='logout':session.clear();return jsonify(ok=True)
    if action not in ('login','register'):return err('无效操作',404)
    if not rate(('login',request.remote_addr),1):return err('操作过快，请稍后重试',429)
    j=request.get_json(silent=True) or {};u=str(j.get('username','')).strip();p=str(j.get('password',''))
    if not 2<=len(u)<=32 or not 8<=len(p)<=128:return err('用户名2–32字符，密码8–128字符')
    with db() as c:
        if action=='register':
            invite=os.getenv('INVITE_CODE','')
            if invite and not secrets.compare_digest(str(j.get('invite','')),invite):return err('邀请码错误',403)
            if os.getenv('ALLOW_REGISTER','1')!='1':return err('注册已关闭',403)
            try:c.execute('INSERT INTO users(username,password) VALUES(?,?)',(u,generate_password_hash(p)))
            except sqlite3.IntegrityError:return err('用户名已存在')
        row=c.execute('SELECT * FROM users WHERE username=?',(u,)).fetchone()
    if not row or not check_password_hash(row['password'],p):return err('用户名或密码错误',401)
    session.clear();session.update(uid=row['id'],username=u,csrf=secrets.token_hex(24));return jsonify(ok=True)
def get_model():
    global MODEL
    if MODEL is None:
        from ultralytics import YOLO
        if not WEIGHTS.is_file():raise RuntimeError('缺少 models/best.pt')
        MODEL=YOLO(str(WEIGHTS))
        if len(MODEL.names)!=3:MODEL=None;raise RuntimeError('模型类别不是三类')
    return MODEL
def threshold(x):
    v=float(x);return max(.05,min(.95,v)) if math.isfinite(v) else .25
def font(size):
    for p in [Path('C:/Windows/Fonts/msyh.ttc'),Path('C:/Windows/Fonts/simhei.ttf'),Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')]:
        if p.exists():return ImageFont.truetype(str(p),size)
    return None
def annotate(frame,r):
    im=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB));draw=ImageDraw.Draw(im);f=font(max(15,min(28,im.width//55))); rows=[]
    b=r.boxes
    if b is not None:
        ids=b.id.int().cpu().tolist() if b.id is not None else [None]*len(b)
        for xy,k,conf,tid in zip(b.xyxy.cpu().tolist(),b.cls.int().cpu().tolist(),b.conf.cpu().tolist(),ids):
            if not 0<=k<3:continue
            x,y,x2,y2=[int(v) for v in xy]; color=COLORS[k]; label=f'{NAMES[k] if f else ["Plastic","Natural","Other"][k]} {conf:.0%}'+(f' #{tid}' if tid is not None else '')
            draw.rectangle((x,y,x2,y2),outline=color,width=max(2,im.width//450));bb=draw.textbbox((0,0),label,font=f);h=bb[3]-bb[1]+8; yy=max(0,y-h);draw.rectangle((x,yy,x+bb[2]+8,yy+h),fill=color);draw.text((x+4,yy+2),label,fill='#071825',font=f)
            rows.append(dict(cls=k,confidence=round(conf,4),box=[x,y,x2,y2],track=tid))
    return cv2.cvtColor(np.array(im),cv2.COLOR_RGB2BGR),rows
def infer(frame,conf):
    with LOCK:r=get_model().predict(frame,imgsz=640,conf=conf,verbose=False)[0]
    return annotate(frame,r)
def counts(rows):return [sum(r['cls']==k for r in rows) for k in range(3)]
def save_record(uid,kind,name,cs,orig,out,detail):
    rid=uuid.uuid4().hex
    with db() as c:c.execute('INSERT INTO records VALUES(?,?,?,?,?,?,?,?,?)',(rid,uid,kind,name,datetime.now().isoformat(timespec='seconds'),json.dumps(cs),orig,out,json.dumps(detail,ensure_ascii=False)))
    return rid
def unpack(r):
    d=dict(r);d['counts']=json.loads(d['counts']);d['detail']=json.loads(d['detail']);return d
def owned(uid,rid):
    with db() as c:r=c.execute('SELECT * FROM records WHERE uid=? AND id=?',(uid,rid)).fetchone()
    return unpack(r) if r else None
def jpg(path,frame):
    ok,b=cv2.imencode('.jpg',frame); 
    if not ok:raise RuntimeError('图像编码失败')
    path.write_bytes(b.tobytes())
def folder(uid):
    p=MEDIA/str(uid);p.mkdir(exist_ok=True);return p
def source(exts,maxbytes):
    sample=request.form.get('sample','');f=request.files.get('file')
    if sample:
        if Path(sample).name!=sample or Path(sample).suffix.lower() not in exts or not (DEMO/sample).is_file():raise ValueError('无效示例')
        return sample,(DEMO/sample).read_bytes()
    if not f or Path(f.filename).suffix.lower() not in exts:raise ValueError('请选择支持的文件格式')
    b=f.read(maxbytes+1)
    if not b or len(b)>maxbytes:raise ValueError('文件为空或超过大小限制')
    return Path(f.filename).name[:180],b
@app.post('/api/image')
@auth
def image():
    try:
        import io
        name,b=source({'.jpg','.jpeg','.png','.webp','.bmp'},15*1024*1024); im=Image.open(io.BytesIO(b));im.load();im=im.convert('RGB');frame=cv2.cvtColor(np.array(im),cv2.COLOR_RGB2BGR)
        start=time.perf_counter();out,rows=infer(frame,threshold(request.form.get('conf',.25)));key=uuid.uuid4().hex;p=folder(session['uid']);orig=key+'_input.jpg';res=key+'_result.jpg';jpg(p/orig,frame);jpg(p/res,out);cs=counts(rows);rid=save_record(session['uid'],'图片',name,cs,orig,res,{'rows':rows,'seconds':round(time.perf_counter()-start,2)})
        return jsonify(id=rid,counts=cs,rows=rows,original=orig,output=res,seconds=round(time.perf_counter()-start,2))
    except Exception as e:app.logger.exception('image');return err('检测失败：'+str(e)[:220])
@app.post('/api/frame')
@auth
def frame():
    if not rate(('frame',session['uid']),.12):return err('帧请求过快',429)
    try:
        f=request.files['file'];b=f.read(2*1024*1024+1)
        if len(b)>2*1024*1024:raise ValueError('帧过大')
        a=cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_COLOR)
        if a is None or a.shape[0]*a.shape[1]>2_000_000:raise ValueError('无效视频帧')
        t=time.perf_counter();out,rows=infer(a,threshold(request.form.get('conf',.25)));ok,buf=cv2.imencode('.jpg',out,[cv2.IMWRITE_JPEG_QUALITY,82]);return jsonify(image='data:image/jpeg;base64,'+base64.b64encode(buf).decode(),counts=counts(rows),seconds=round(time.perf_counter()-t,3))
    except Exception as e:return err(str(e)[:220])
@app.post('/api/video')
@auth
def video():
    if not ACTIVE.acquire(blocking=False):return err('视频任务繁忙，请稍后重试',429)
    try:
        name,b=source({'.mp4','.avi','.mov','.mkv'},100*1024*1024);conf=threshold(request.form.get('conf',.25));uid=session['uid'];key=uuid.uuid4().hex;p=folder(uid);src=key+Path(name).suffix.lower();(p/src).write_bytes(b)
        with JOBLOCK:JOBS[key]={'uid':uid,'state':'running','progress':0,'message':'准备视频'}
        threading.Thread(target=video_worker,args=(uid,key,src,name,conf),daemon=True).start();return jsonify(job=key)
    except Exception as e:ACTIVE.release();return err(str(e)[:220])
def ffmpeg_path():
    exe=shutil.which('ffmpeg')
    if exe:return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:return None
def video_worker(uid,key,src,name,conf):
    p=folder(uid);cap=None;writer=None;temp=p/(key+'_temp.mp4');out=key+'_result.mp4'
    def update(**kw):
        with JOBLOCK:JOBS[key].update(kw)
    try:
        cap=cv2.VideoCapture(str(p/src));fps=cap.get(cv2.CAP_PROP_FPS) or 25; total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));w=int(cap.get(3));h=int(cap.get(4))
        if not cap.isOpened() or min(w,h)<2 or not math.isfinite(fps) or fps<=0:raise ValueError('无法读取视频')
        if total>fps*180:raise ValueError('演示版视频最长180秒')
        scale=min(1,1280/max(w,h));w=max(2,int(w*scale)//2*2);h=max(2,int(h*scale)//2*2)
        writer=cv2.VideoWriter(str(temp),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
        if not writer.isOpened():raise RuntimeError('无法创建输出视频')
        # 每个视频使用独立 ByteTrack 实例，避免跨用户/跨视频轨迹污染。
        from ultralytics import YOLO
        with LOCK:tracker=YOLO(str(WEIGHTS))
        seen={};n=0;peak=[0,0,0];t=time.perf_counter()
        while n<min(int(fps*180),12000):
            ok,frame=cap.read()
            if not ok:break
            frame=cv2.resize(frame,(w,h))
            with LOCK:r=tracker.track(frame,persist=True,tracker='bytetrack.yaml',imgsz=640,conf=conf,verbose=False)[0]
            painted,rows=annotate(frame,r);writer.write(painted);n+=1
            for row in rows:
                if row['track'] is not None:seen.setdefault(row['track'],row['cls'])
            peak=[max(a,b) for a,b in zip(peak,counts(rows))]
            if n%5==0:update(progress=min(95,round(95*n/max(total,n))),message=f'已处理 {n} 帧',fps=round(n/max(.001,time.perf_counter()-t),1))
        writer.release();writer=None
        if not n:raise RuntimeError('视频没有可读帧')
        ff=ffmpeg_path()
        if ff:
            proc=subprocess.run([ff,'-y','-i',str(temp),'-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart','-an',str(p/out)],capture_output=True,timeout=180)
            if proc.returncode!=0:raise RuntimeError('H.264转换失败')
        else:temp.replace(p/out)
        cs=[sum(v==k for v in seen.values()) for k in range(3)];detail={'frames':n,'peak':peak,'tracking':'ByteTrack轨迹ID估算，可能重复或漏计','seconds':round(time.perf_counter()-t,1),'browser_codec':'H264' if ff else 'MP4V，浏览器可能不支持'};rid=save_record(uid,'视频',name,cs,src,out,detail);update(state='done',progress=100,counts=cs,output=out,id=rid,detail=detail,message='处理完成')
    except Exception as e:app.logger.exception('video');update(state='error',message=str(e)[:220])
    finally:
        if cap:cap.release()
        if writer:writer.release()
        temp.unlink(missing_ok=True);ACTIVE.release()
@app.get('/api/job/<key>')
@auth
def job(key):
    with JOBLOCK:j=JOBS.get(key);return jsonify(j) if j and j['uid']==session['uid'] else err('任务不存在',404)
@app.get('/api/records')
@auth
def records():
    with db() as c: rows=c.execute('SELECT * FROM records WHERE uid=? ORDER BY created DESC LIMIT 500',(session['uid'],)).fetchall()
    return jsonify([unpack(r) for r in rows])
@app.get('/media/<name>')
@auth
def media(name):return send_from_directory(folder(session['uid']),name,as_attachment=request.args.get('download')=='1')
@app.get('/api/report/<rid>')
@auth
def report(rid):
    r=owned(session['uid'],rid)
    if not r:return err('记录不存在',404)
    txt='清流智检2.0 巡检报告\n'+r['created']+'\n'+r['name']+'\n'+r['kind']+'\n'+'\n'.join(f'{n}: {v}' for n,v in zip(NAMES,r['counts']))+'\n'+json.dumps(r['detail'],ensure_ascii=False,indent=2)+'\n仅供人工巡检辅助，不代表水质等级或正式治理决策。'
    from flask import Response
    return Response('\ufeff'+txt,mimetype='text/plain',headers={'Content-Disposition':'attachment; filename=inspection-'+rid+'.txt'})
@app.get('/api/status')
@auth
def status():return jsonify(weight=WEIGHTS.exists(),ai=bool(os.getenv('DASHSCOPE_API_KEY')),model=os.getenv('QWEN_MODEL','qwen-plus'),ffmpeg=bool(ffmpeg_path()))
@app.post('/api/ai')
@auth
def ai():
    if not rate(('ai',session['uid']),3):return err('请求过快',429)
    j=request.get_json(silent=True) or {};q=str(j.get('question',''))[:2000];site=str(j.get('site',''))[:1000];rid=str(j.get('record',''));r=owned(session['uid'],rid) if rid else None
    context={'现场信息':site,'检测结果': {'类型':r['kind'],'数量':dict(zip(NAMES,r['counts'])),'说明':r['detail'].get('tracking','单图检测')} if r else '未选检测记录'}
    key=os.getenv('DASHSCOPE_API_KEY','');
    if not key:
        cs=r['counts'] if r else [0,0,0];priority='优先人工复核' if cs[0]>=6 or cs[2]>=3 or '湍急' in site else '常规人工巡检';return jsonify(mode='本地规则（未接入大模型）',answer=f'{priority}\n1. 核对水面与岸边目标，排除误检。\n2. 塑料垃圾及其他杂物按现场条件分类清理；自然漂浮物不默认视为污染。\n3. 禁止在危险水流中自行涉水，交由有资质人员处理。\n4. 清理后复拍并记录。\n本地规则不具备自由问答能力；请配置API密钥启用通义千问。')
    if not q.strip():return err('请输入问题')
    if rid and not r:return err('检测记录不存在',404)
    uid=session['uid']; day=datetime.now().date().isoformat(); call=uuid.uuid4().hex
    with db() as c:
        c.execute('BEGIN IMMEDIATE')
        if c.execute('SELECT COUNT(*) FROM ai_usage WHERE uid=? AND day=?',(uid,day)).fetchone()[0]>=AI_DAILY:return err('今日个人调用次数已达上限',429)
        if c.execute('SELECT COUNT(*) FROM ai_usage WHERE day=?',(day,)).fetchone()[0]>=AI_GLOBAL:return err('今日平台调用次数已达上限',429)
        c.execute('INSERT INTO ai_usage VALUES(?,?,?,?,?,?,?)',(call,uid,day,'pending',None,None,None))
    history=[]
    for m in (j.get('history') or [])[-6:]:
        if isinstance(m,dict) and m.get('role') in ('user','assistant'):history.append({'role':m['role'],'content':str(m.get('content',''))[:2000]})
    messages=[{'role':'system','content':'你是水域巡检辅助助手。依据检测数据及现场条件，用中文给出简洁、可执行、保守的核查及分类清理建议。不要编造水质、政策、目标数量，不将自然漂浮物一概视为垃圾，不建议危险涉水。视频轨迹数仅为估算。缺失信息明确指出。仅辅助人工决策。使用Markdown标题、列表、加粗。'},*history,{'role':'user','content':json.dumps(context,ensure_ascii=False)+'\n问题：'+q}]
    def event(obj):return json.dumps(obj,ensure_ascii=False)+'\n'
    def generate():
        state='failed'; u={}; has_text=False; done=False
        try:
            base=os.getenv('QWEN_BASE_URL','https://dashscope.aliyuncs.com/compatible-mode/v1').rstrip('/')
            with requests.post(base+'/chat/completions',headers={'Authorization':'Bearer '+key},json={'model':os.getenv('QWEN_MODEL','qwen-plus'),'messages':messages,'stream':True,'stream_options':{'include_usage':True},'max_tokens':1800},timeout=(10,90),stream=True) as res:
                res.raise_for_status();res.encoding='utf-8'
                for line in res.iter_lines(chunk_size=128,decode_unicode=True):
                    if not line or not line.startswith('data:'):continue
                    data=line[5:].strip()
                    if data=='[DONE]':done=True;break
                    obj=json.loads(data)
                    if obj.get('error'):raise RuntimeError('provider error')
                    if isinstance(obj.get('usage'),dict):u=obj['usage']
                    for choice in obj.get('choices',[]):
                        if choice.get('finish_reason'):done=True
                        delta=choice.get('delta',{}).get('content')
                        if isinstance(delta,str) and delta:has_text=True;yield event({'delta':delta})
                if not has_text or not done:raise RuntimeError('incomplete response')
            state='success'
        except Exception as e:
            app.logger.warning('AI stream failed: %s',type(e).__name__);yield event({'error':'大模型调用失败或中断，请检查模型权限、免费额度及网络。已显示内容可能不完整。'})
        finally:
            def num(k):
                v=u.get(k);return v if isinstance(v,int) and v>=0 else None
            with db() as c:c.execute('UPDATE ai_usage SET state=?,prompt=?,completion=?,total=? WHERE id=?',(state,num('prompt_tokens'),num('completion_tokens'),num('total_tokens'),call))
        yield event({'done':True,'ok':state=='success','usage':usage(uid)})
    return Response(stream_with_context(generate()),mimetype='application/x-ndjson',headers={'X-Accel-Buffering':'no'})
if __name__=='__main__':
    from waitress import serve
    print('清流智检2.0: http://127.0.0.1:5000');serve(app,host=os.getenv('HOST','127.0.0.1'),port=int(os.getenv('PORT','5000')),threads=8,max_request_body_size=110*1024*1024)
