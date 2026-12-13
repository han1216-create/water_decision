清流智检2.0——AI水域智能巡检与治理决策平台
================================================
一、Windows启动（建议保留原版网站）
1. 解压整个压缩包，不要直接在压缩文件内运行。
2. 关闭旧网站（避免5000端口冲突），进入 water_decision_web_v2。
3. 双击 setup.bat 安装依赖。默认使用 D:\yolo_env\Scripts\python.exe，若不存在则使用PATH中的python。建议在原先已能训练YOLO26的GPU环境安装，不要随意重装torch。如果路径不同，用记事本编辑两个bat中的PY路径。
4. 双击 start.bat，出现服务启动信息后，在浏览器打开 http://127.0.0.1:5000 。
5. 首次使用点击注册，自行设置用户名和至少8位密码，无内置账号或默认密码。注册后自动登录。
6. 图片检测页面选择内置样本，运行检测。第一次加载权重较慢。再尝试视频检测和摄像头。
如果你不想双击，也可以在PyCharm终端进入项目目录后执行：
  D:\yolo_env\Scripts\python.exe -m pip install -r requirements.txt
  D:\yolo_env\Scripts\python.exe app.py
安装失败时检查网络、Python版本及现有环境。Ultralytics需支持YOLO26。若已有可用版本，应优先复用。若CUDA=False，仍可能在CPU运行，但视频速度会明显降低。

二、模型及功能
models/best.pt 与旧网站和实验组C原训练权重逐字节一致（SHA256：c3473f95a1c8f2d282b3de24696b351b95127df1bdc5739fa465f7140cb2c197）。app.py 中 get_model() 加载此文件，infer() 调用 predict；视频任务独立加载同一权重，调用 track(persist=True,tracker='bytetrack.yaml')。
内置6张图片、2段视频及C组原始实验图。图片与视频是演示素材，不作为独立测试集。
图片：15MB上限，检测框、类别、置信度、坐标、结果下载和报告。
视频：100MB、180秒上限；逐帧检测和ByteTrack，进度、处理FPS、轨迹ID估算、结果下载。输出静音，使用FFmpeg或imageio-ffmpeg转换H.264；若均不可用，MP4V可能无法在浏览器播放。轨迹断裂或ID切换可能导致重复/漏计，不是实际垃圾总数。当前最多2个视频任务，任务在服务重启时不恢复。
摄像头：浏览器授权后连续传输JPEG帧，服务器推理，显示当前帧数量及实际端到端FPS。不会保存摄像头画面，也不跨帧计数。实际速度取决于网络和硬件。
记录：SQLite按用户隔离，仪表盘展示最近500条记录，图片检测框和视频轨迹数分开统计。报告TXT，AI建议可独立导出。前端图表为本地CSS实现，无ECharts/CDN依赖。主题随浏览器记忆。

三、连接通义千问（可选）
1. 打开阿里云百炼控制台 https://bailian.console.aliyun.com/ ，创建API Key并确认模型调用权限、区域及余额。可能产生费用。
2. 用记事本打开项目根目录.env（如没有，从.env.example复制），填写 DASHSCOPE_API_KEY=你的密钥。
3. QWEN_BASE_URL 与 QWEN_MODEL 按控制台给出的OpenAI兼容接口地址和模型名填写。默认是旧的中国内地兼容地址与qwen-plus；若控制台要求工作空间专属域名，请替换为该域名（结尾 /compatible-mode/v1，不包含 /chat/completions）。密钥区域必须对应。
4. 重启服务，进入AI治理助手，选择检测记录、输入现场条件及问题。当前为完整回复+多轮对话，非流式。无密钥时明确显示本地规则，密钥错误时显示失败而不是伪造回答。
5. 密钥仅保存在后端.env，不要发给他人，不要上传到公开仓库。仅检测统计、问题和现场信息传给云端，不上传图像。不要输入个人隐私。
官方文档：https://help.aliyun.com/en/model-studio/compatibility-of-openai-with-dashscope

四、异地访问（尚未实际部署）
推荐先在本机完成检测测试。对于三名成员及老师短期展示，可使用支持HTTPS和访问控制的可信反向隧道/反向代理（例如Cloudflare Tunnel配合Access），把HTTPS入口代理到 http://127.0.0.1:5000 。需要自行安装配置、账号及域名（视服务而定）。不要直接开放5000端口或运行Flask debug。
部署前：设置.env中的INVITE_CODE为足够随机的值，注册完成后设置ALLOW_REGISTER=0，HTTPS访问时设置SECURE_COOKIE=1并重启（这时普通本地HTTP可能不能登录；本地测试改回0）。外部入口还应开启额外身份验证、请求速率及上传大小限制，避免陌生人消耗GPU/API。服务器必须持续开机联网。只面向受信任用户的课堂原型，不是已经通过安全审计的生产系统。
摄像头由访问网站的设备提供，远程用户需要在HTTPS页面授权。HTTPS地址并未预先创建。

五、验证状态
已核对模型SHA256、素材文件、Python与JavaScript语法。当前生成环境缺少Flask/Ultralytics且无法安装，未完成真实推理、登录端到端、摄像头、AI API或公网部署测试。不要在路演时把尚未验证的功能说成已测试。请先本机依次确认注册、图片、视频、摄像头、历史、AI连接。
