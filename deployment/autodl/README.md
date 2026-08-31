# AutoDL 部署与网页使用

本部署将两个姿态环境隔离：

- `opencap-mixmodel`：Python 3.9、WHAM、OpenCap、OpenSim 4.4 和网页服务。
- `gvhmr`：现代 CUDA/PyTorch 和 GVHMR 视频推理。

两条姿态路径最终共享仓库内的 `Gait2354_MoBL_ARMS_FullBody.osim`、Scale/IK 和 118 肌肉 Static Optimization。

## 1. 创建实例和取得代码

选择 Ubuntu 22.04、NVIDIA GPU 和带 Conda 的 AutoDL 基础镜像。系统 Python 需要 3.10+ 以创建 GVHMR 环境；WHAM/OpenSim 的 Python 3.9 由脚本另行创建。建议代码放在系统盘，权重、上传和结果放在 `/root/autodl-tmp` 数据盘。

```bash
git clone --recursive https://github.com/YOUR_NAME/opencap-mixmodel.git
cd opencap-mixmodel
```

私有仓库应使用你自己的 GitHub Deploy Key、SSH Key 或短期 Token，不要把凭据写入仓库。

## 2. 安装基础环境

```bash
chmod +x deployment/autodl/*.sh
deployment/autodl/setup.sh
```

默认 GVHMR 使用 `cu124`。如果实例驱动只适合其他受支持版本，在安装前设置，例如：

```bash
GVHMR_CUDA_EXTRA=cu126 deployment/autodl/setup.sh
```

不要在 AutoDL 内覆盖 NVIDIA 主机驱动；PyTorch CUDA 版本应与 `nvidia-smi` 显示的驱动能力匹配。

## 3. 下载授权模型

SMPL/SMPL-X 不允许随代码公开分发。先分别注册并接受 SMPL 和 SMPL-X 许可证，然后在服务器执行：

```bash
GVHMR_CHECKPOINTS=/root/autodl-tmp/opencap_mixmodel_data/gvhmr/checkpoints \
GVHMR_BODY_MODELS=/root/autodl-tmp/opencap_mixmodel_data/gvhmr/body_models \
/root/autodl-tmp/opencap_mixmodel_data/envs/gvhmr/bin/gvhmr auth smpl
conda activate opencap-mixmodel
cd WHAM
bash fetch_demo_data.sh
cd ..
```

不要把密码、下载后的身体模型或 checkpoint 提交回 GitHub。

## 4. 检查环境

```bash
deployment/autodl/check.sh
```

`[缺失]` 会阻止服务可靠运行；`[提示]` 通常表示只有 WHAM 或 GVHMR 中的一条暂不可用。

## 5. 启动网页服务

建议在 `tmux` 中启动，以免本地 SSH 断开后服务退出：

```bash
tmux new -s opencap
deployment/autodl/start.sh
```

按 `Ctrl-b`、再按 `d` 可退出 tmux 而不终止服务。重新进入：

```bash
tmux attach -t opencap
```

启动脚本默认监听 `0.0.0.0:6006`，并在首次启动时生成访问令牌：

```text
/root/autodl-tmp/opencap_mixmodel_data/web_token
```

在 AutoDL 控制台打开实例的“自定义服务”，复制 6006 对应地址，在末尾添加启动日志显示的 `?token=...`。首次验证后浏览器保存 HttpOnly Cookie，并自动移除地址栏中的令牌。

如果不希望使用公网自定义服务，可以监听本机并通过 SSH 隧道：

```bash
OPENCAP_WEB_HOST=127.0.0.1 deployment/autodl/start.sh
```

本地电脑执行：

```bash
ssh -CNg -L 8080:127.0.0.1:6006 root@AUTODL_HOST -p SSH_PORT
```

然后打开 `http://127.0.0.1:8080/?token=服务器令牌`。

## 6. 网页工作流

1. 选择“GVHMR（速度优先）”或“WHAM + OpenCap（完整精修）”。
2. 选择本地视频并填写身高、体重、性别和动作场景。
3. 提交后保持页面开启；服务器顺序处理任务。
4. 完成后网页加载 3D 节点、肌肉激活时间曲线，并提供 MOT、OSIM、JSON 等结果下载。

服务器数据默认位于：

```text
/root/autodl-tmp/opencap_mixmodel_data/
├── envs/gvhmr/
├── gvhmr/checkpoints/
├── gvhmr/body_models/
├── wham/checkpoints/
├── wham/dataset/
├── results/
├── web_runs/
├── logs/
└── web_token
```

## 7. 更新代码

在没有本地服务器改动时：

```bash
git pull --ff-only
git submodule update --init --recursive
```

Python源码和网页修改通常重启服务即可。依赖或锁定版本变化时重新执行 `setup.sh`。

## 安全与结果解释

- 不要公开分享带 `token` 的首次访问链接；泄露后删除 `web_token` 并重启即可生成新令牌。
- 上传视频和结果不进入 Git；重要结果应及时下载备份。
- Static Optimization 激活是模型估计，不是 EMG；GRF 是模型估算，不是力板实测。
- 当前项目及 SMPL/SMPL-X 资源包含非商业许可限制。
